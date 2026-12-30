"""
TripMate AI - LangGraph travel planner.

Flow:
START -> supervisor/guardrail -> selected specialist agents -> itinerary draft
      -> human approval interrupt -> (revise -> itinerary draft) OR (approve -> final)
"""

import asyncio
import json
import os
import re
import uuid
from typing import Annotated, Any, TypedDict
from operator import add

import certifi
import psycopg
from dotenv import load_dotenv
from psycopg.rows import dict_row
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage
from langchain_groq import ChatGroq
from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from mcp_client import (
    aviation_mcp_call,
    extract_destination,
    forecast_mcp_search,
    tavily_mcp_search,
    weather_mcp_search,
)

# ---------------------------------------------------------------------
# Environment and model
# ---------------------------------------------------------------------

load_dotenv()
os.environ.setdefault("SSL_CERT_FILE", certifi.where())
os.environ.setdefault("REQUESTS_CA_BUNDLE", certifi.where())

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
if not GROQ_API_KEY:
    raise RuntimeError("GROQ_API_KEY is missing. Add it to your .env file.")

DATABASE_URL = os.getenv("DATABASE_URL")
if not DATABASE_URL:
    raise RuntimeError("DATABASE_URL is missing. Add your PostgreSQL URL to .env.")

if "sslmode=" not in DATABASE_URL:
    separator = "&" if "?" in DATABASE_URL else "?"
    DATABASE_URL = f"{DATABASE_URL}{separator}sslmode=require"

# Override GROQ_MODEL in .env if you want to use another Groq model.
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")

llm = ChatGroq(
    model=GROQ_MODEL,
    api_key=GROQ_API_KEY,
    temperature=0,
    max_tokens=1200,
)

MAX_AGENT_CHARS = 3500


# ---------------------------------------------------------------------
# State and shared helpers
# ---------------------------------------------------------------------

class TravelState(TypedDict, total=False):
    messages: Annotated[list[AnyMessage], add]
    user_query: str

    guardrail_allowed: bool
    guardrail_reason: str
    selected_agents: list[str]
    trip_constraints: dict[str, Any]
    supervisor_reasoning: str

    flight_results: str
    hotel_results: str
    weather_results: str
    budget_results: str
    itinerary: str

    approval_request: str
    approved: bool
    human_feedback: str
    final_response: str
    llm_calls: int


AGENT_ORDER = [
    "flight_agent",
    "hotel_agent",
    "weather_agent",
    "budget_agent",
    "itinerary_agent",
]
KNOWN_AGENTS = set(AGENT_ORDER)


def _empty_constraints() -> dict[str, Any]:
    return {
        "destination": "",
        "origin": "",
        "duration": "",
        "budget": "",
        "travel_style": "",
        "special_preferences": [],
    }


def _clip(value: Any, limit: int = MAX_AGENT_CHARS) -> str:
    """Bound tool/agent output so downstream prompts do not exceed TPM limits."""
    text = str(value or "")
    if len(text) <= limit:
        return text
    return text[:limit] + "\n...[content shortened to control prompt size]"


def _llm_text(system_prompt: str, user_prompt: str, max_tokens: int = 1000) -> str:
    response = llm.bind(max_tokens=max_tokens).invoke(
        [
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_prompt),
        ]
    )
    return str(response.content)


def _json_from_llm(raw_text: str) -> dict[str, Any]:
    """Parse a JSON object, including when the model wraps it in code fences."""
    text = raw_text.strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.IGNORECASE)
    start = text.find("{")
    end = text.rfind("}")
    if start < 0 or end < start:
        raise ValueError("The model did not return a JSON object.")
    parsed = json.loads(text[start : end + 1])
    if not isinstance(parsed, dict):
        raise ValueError("Expected a JSON object.")
    return parsed


def _run_async(coro):
    """Run an async MCP call from a synchronous LangGraph node.

    FastAPI invokes the graph in a worker thread (see app.py), so asyncio.run
    gets a dedicated event loop without patching the ASGI server's event loop.
    """
    return asyncio.run(coro)


# ---------------------------------------------------------------------
# Supervisor + input guardrail
# ---------------------------------------------------------------------

def supervisor_agent(state: TravelState) -> dict[str, Any]:
    query = state["user_query"]
    calls = state.get("llm_calls", 0)

    guardrail_prompt = f"""
Classify whether the user's request is appropriate for a travel-planning assistant.

ALLOWED: travel planning or travel information, including destinations, flights,
airports, hotels, weather, budgets, visas, transport, sightseeing, restaurants,
packing, and itineraries. Missing travel details are not a reason to block.

BLOCK: clearly unrelated requests and requests seeking instructions for violence,
weapons, illegal activity, evading law enforcement, or other harmful wrongdoing.
If a request mixes travel planning with harmful instructions, block it.

Return ONLY valid JSON:
{{"allowed": true, "reason": "short explanation"}}

USER REQUEST:
{query}
"""

    # Fail closed: if guardrail classification fails, no specialist agent runs.
    try:
        guardrail_data = _json_from_llm(
            _llm_text(
                "You are a strict input safety and scope classifier. Return JSON only.",
                guardrail_prompt,
                max_tokens=250,
            )
        )
        calls += 1
        allowed_value = guardrail_data.get("allowed")
        if not isinstance(allowed_value, bool):
            raise ValueError("Guardrail response is missing a boolean 'allowed' field.")
        allowed = allowed_value
        reason = str(guardrail_data.get("reason", "")).strip()
    except Exception as exc:
        allowed = False
        reason = (
            "The request could not be validated safely. Please rephrase it as a "
            "clear travel-planning question and try again."
        )
        print(f"Guardrail validation failed closed: {type(exc).__name__}: {exc}")

    if not allowed:
        return {
            "guardrail_allowed": False,
            "guardrail_reason": reason or "This request is outside TripMate AI's travel-planning scope.",
            "selected_agents": [],
            "trip_constraints": _empty_constraints(),
            "supervisor_reasoning": "Request blocked before specialist execution.",
            "final_response": reason or "TripMate AI can only help with travel-related requests.",
            "messages": [AIMessage(content="Input guardrail blocked the request.")],
            "llm_calls": calls,
        }

    supervisor_prompt = f"""
You are the supervisor of a multi-agent travel-planning system.
Choose only the specialist agents needed for the request.

Available agents:
- flight_agent: flights, airports, airlines, routes, airfare, or booking advice
- hotel_agent: hotels, accommodation, neighborhoods, or places to stay
- weather_agent: weather, climate, season, forecast, or packing advice
- budget_agent: costs, affordability, price limits, or budget feasibility
- itinerary_agent: integrates the selected information into a draft; ALWAYS include it

Return ONLY valid JSON matching this schema:
{{
  "selected_agents": ["flight_agent", "hotel_agent", "weather_agent", "budget_agent", "itinerary_agent"],
  "trip_constraints": {{
    "destination": "",
    "origin": "",
    "duration": "",
    "budget": "",
    "travel_style": "",
    "special_preferences": []
  }},
  "reasoning": ""
}}

USER REQUEST:
{query}
"""

    try:
        data = _json_from_llm(
            _llm_text(
                "You route work to travel specialist agents. Return JSON only.",
                supervisor_prompt,
                max_tokens=500,
            )
        )
        calls += 1
        requested = data.get("selected_agents", [])
        if not isinstance(requested, list):
            requested = []
        selected = [name for name in AGENT_ORDER if name in requested and name in KNOWN_AGENTS]
        if "itinerary_agent" not in selected:
            selected.append("itinerary_agent")

        constraints = _empty_constraints()
        supplied_constraints = data.get("trip_constraints", {})
        if isinstance(supplied_constraints, dict):
            constraints.update(
                {key: value for key, value in supplied_constraints.items() if key in constraints}
            )
        reasoning = str(data.get("reasoning", "")).strip() or "Specialists selected based on the travel request."
    except Exception as exc:
        # The request has already passed the guardrail. A routing failure falls
        # back to the full workflow rather than silently omitting travel research.
        print(f"Supervisor fallback: {type(exc).__name__}: {exc}")
        selected = AGENT_ORDER.copy()
        constraints = _empty_constraints()
        reasoning = "Supervisor parsing failed; the complete travel workflow was selected."

    return {
        "guardrail_allowed": True,
        "guardrail_reason": reason,
        "selected_agents": selected,
        "trip_constraints": constraints,
        "supervisor_reasoning": reasoning,
        "messages": [AIMessage(content="Supervisor completed agent routing.")],
        "llm_calls": calls,
    }


def guardrail_blocked_agent(state: TravelState) -> dict[str, Any]:
    message = state.get("final_response") or state.get("guardrail_reason") or (
        "This request was blocked by the input guardrail."
    )
    return {"final_response": message, "messages": [AIMessage(content=message)]}


# ---------------------------------------------------------------------
# Specialist agents
# ---------------------------------------------------------------------

def flight_agent(state: TravelState) -> dict[str, Any]:
    query = state["user_query"]
    try:
        airports = _run_async(aviation_mcp_call("list_airports"))
        airlines = _run_async(aviation_mcp_call("list_airlines"))
        prompt = f"""
Travel request: {query}

Airport data:
{_clip(airports, 1800)}

Airline data:
{_clip(airlines, 1800)}

Provide concise guidance on likely departure/arrival airports, airlines serving
the route, typical duration, indicative airfare range (only if supported),
peak-season warnings, and booking advice. Clearly distinguish estimates from
live prices. Never invent a live ticket price.
"""
        result = _llm_text("You are an expert flight-planning assistant.", prompt, 700)
    except Exception as exc:
        result = f"Flight information is temporarily unavailable: {type(exc).__name__}: {exc}"
    return {
        "flight_results": _clip(result),
        "messages": [AIMessage(content="Flight research completed.")],
        "llm_calls": state.get("llm_calls", 0) + 1,
    }


def hotel_agent(state: TravelState) -> dict[str, Any]:
    query = f"Find useful hotel and accommodation options for this trip: {state['user_query']}"
    try:
        results = _run_async(tavily_mcp_search(query))
        result_text = _clip(results)
    except Exception as exc:
        result_text = (
            "Live hotel search is temporarily unavailable. Provide only general "
            f"accommodation guidance and label it as non-live. Error: {type(exc).__name__}: {exc}"
        )
    return {
        "hotel_results": result_text,
        "messages": [AIMessage(content="Hotel research completed.")],
        "llm_calls": state.get("llm_calls", 0) + 1,
    }


def weather_agent(state: TravelState) -> dict[str, Any]:
    try:
        city = extract_destination(state["user_query"])
        current = _run_async(weather_mcp_search(city))
        forecast = _run_async(forecast_mcp_search(city))
        result = f"Current weather:\n{_clip(current, 1400)}\n\nForecast:\n{_clip(forecast, 1400)}"
    except Exception as exc:
        result = (
            "Live weather information is temporarily unavailable. Give general "
            "seasonal guidance and advise the traveler to verify the forecast "
            f"before departure. Details: {type(exc).__name__}: {exc}"
        )
    return {
        "weather_results": _clip(result),
        "messages": [AIMessage(content="Weather research completed.")],
        "llm_calls": state.get("llm_calls", 0) + 1,
    }


def budget_agent(state: TravelState) -> dict[str, Any]:
    prompt = f"""
Assess the trip's budget feasibility.

User request: {state['user_query']}
Trip constraints: {state.get('trip_constraints', {})}
Flight research: {_clip(state.get('flight_results', ''), 1200)}
Hotel research: {_clip(state.get('hotel_results', ''), 1200)}
Weather research: {_clip(state.get('weather_results', ''), 800)}

Return approximate cost categories, budget risks, saving suggestions, and overall
feasibility. State the currency and assumptions when possible. Do not present
estimates as confirmed prices.
"""
    try:
        result = _llm_text("You are a practical travel budget analyst.", prompt, 700)
    except Exception as exc:
        result = f"Budget analysis unavailable: {type(exc).__name__}: {exc}"
    return {
        "budget_results": _clip(result),
        "messages": [AIMessage(content="Budget assessment completed.")],
        "llm_calls": state.get("llm_calls", 0) + 1,
    }


def itinerary_agent(state: TravelState) -> dict[str, Any]:
    feedback = state.get("human_feedback", "").strip()
    revision_block = (
        f"\n\nHUMAN REVISION FEEDBACK (must be applied):\n{feedback}\n"
        if feedback
        else ""
    )

    prompt = f"""
Create a practical, detailed DRAFT travel itinerary for human review.

Original user request:
{state['user_query']}

Trip constraints:
{state.get('trip_constraints', {})}

Flight research:
{_clip(state.get('flight_results', ''), 1700)}

Hotel research:
{_clip(state.get('hotel_results', ''), 1700)}

Weather research:
{_clip(state.get('weather_results', ''), 1300)}

Budget analysis:
{_clip(state.get('budget_results', ''), 1300)}
{revision_block}

Include:
1. Trip summary and assumptions
2. Flight guidance (do not invent confirmed availability or prices)
3. Accommodation suggestions
4. Weather and packing advice
5. Day-by-day itinerary
6. Approximate budget with currency and assumptions
7. Important items the traveler should verify before booking

Clearly label unverified prices and unavailable live data. Do not claim that
anything has been booked. The result is a draft requiring human approval.
"""
    result = _llm_text("You are a careful travel planner. Produce a useful draft, not a booking confirmation.", prompt, 1400)
    return {
        "itinerary": _clip(result, 9000),
        "approval_request": (
            "Review this draft. Approve it to generate the final plan, or provide "
            "specific feedback to request another draft."
        ),
        "messages": [AIMessage(content="Draft itinerary prepared for human review.")],
        "llm_calls": state.get("llm_calls", 0) + 1,
    }


# ---------------------------------------------------------------------
# Human-in-the-loop approval
# ---------------------------------------------------------------------

def human_approval_agent(state: TravelState) -> dict[str, Any]:
    """Pause the graph until the user approves or requests a revision."""
    review = interrupt(
        {
            "question": "Do you approve this itinerary?",
            "draft_itinerary": state.get("itinerary", ""),
            "approval_request": state.get("approval_request", ""),
            "selected_agents": state.get("selected_agents", []),
            "supervisor_reasoning": state.get("supervisor_reasoning", ""),
            "expected_response": {
                "approved": True,
                "feedback": "Optional revision feedback",
            },
        }
    )

    if not isinstance(review, dict):
        review = {}

    approved = review.get("approved") is True
    feedback = str(review.get("feedback", "")).strip()

    if not approved and not feedback:
        feedback = "Please improve the draft and provide a clearer, more practical itinerary."

    return {
        "approved": approved,
        "human_feedback": feedback,
        "messages": [
            AIMessage(
                content=(
                    "Human approved the draft."
                    if approved
                    else "Human requested a revision; another draft will be generated."
                )
            )
        ],
    }


def route_after_human_review(state: TravelState) -> str:
    # A rejected draft loops back to itinerary_agent and pauses for review again.
    return "final_agent" if state.get("approved") is True else "itinerary_agent"


# ---------------------------------------------------------------------
# Final response (reachable only after explicit approval)
# ---------------------------------------------------------------------

def final_agent(state: TravelState) -> dict[str, Any]:
    if state.get("approved") is not True:
        raise RuntimeError("Finalization blocked: explicit human approval is required.")

    prompt = f"""
Prepare the final polished travel plan. The user has explicitly approved the
draft, so preserve its core decisions and improve clarity without inventing facts.

User request: {state['user_query']}
Constraints: {state.get('trip_constraints', {})}
Approved draft:
{_clip(state.get('itinerary', ''), 6500)}

Human feedback (if any):
{_clip(state.get('human_feedback', ''), 800)}

Return clear sections:
1. Trip Summary
2. Flight Information
3. Hotel Suggestions
4. Weather Information
5. Day-by-Day Itinerary
6. Estimated Budget
7. Final Recommendations and booking checks

Do not say that flights or hotels are booked. Label estimates and unavailable
live information clearly.
"""
    response = _llm_text(
        "You are a professional travel assistant. The user has approved the draft.",
        prompt,
        max_tokens=1500,
    )
    return {
        "final_response": response,
        "messages": [AIMessage(content=response)],
        "llm_calls": state.get("llm_calls", 0) + 1,
    }


# ---------------------------------------------------------------------
# Graph routing
# ---------------------------------------------------------------------

ROUTE_MAP = {
    "guardrail_blocked": "guardrail_blocked",
    "flight_agent": "flight_agent",
    "hotel_agent": "hotel_agent",
    "weather_agent": "weather_agent",
    "budget_agent": "budget_agent",
    "itinerary_agent": "itinerary_agent",
}


def route_from_supervisor(state: TravelState) -> str:
    if not state.get("guardrail_allowed", False):
        return "guardrail_blocked"
    selected = state.get("selected_agents", [])
    for agent in AGENT_ORDER:
        if agent in selected:
            return agent
    return "itinerary_agent"


def route_after_agent(current_agent: str):
    def _route(state: TravelState) -> str:
        selected = state.get("selected_agents", [])
        current_index = AGENT_ORDER.index(current_agent)
        for next_agent in AGENT_ORDER[current_index + 1 :]:
            if next_agent in selected:
                return next_agent
        return "itinerary_agent"
    return _route


workflow = StateGraph(TravelState)
workflow.add_node("supervisor", supervisor_agent)
workflow.add_node("guardrail_blocked", guardrail_blocked_agent)
workflow.add_node("flight_agent", flight_agent)
workflow.add_node("hotel_agent", hotel_agent)
workflow.add_node("weather_agent", weather_agent)
workflow.add_node("budget_agent", budget_agent)
workflow.add_node("itinerary_agent", itinerary_agent)
workflow.add_node("human_approval", human_approval_agent)
workflow.add_node("final_agent", final_agent)

workflow.add_edge(START, "supervisor")
workflow.add_conditional_edges("supervisor", route_from_supervisor, ROUTE_MAP)

for agent_name in ("flight_agent", "hotel_agent", "weather_agent", "budget_agent"):
    workflow.add_conditional_edges(
        agent_name,
        route_after_agent(agent_name),
        ROUTE_MAP,
    )

workflow.add_edge("itinerary_agent", "human_approval")
workflow.add_conditional_edges(
    "human_approval",
    route_after_human_review,
    {
        "itinerary_agent": "itinerary_agent",
        "final_agent": "final_agent",
    },
)
workflow.add_edge("final_agent", END)
workflow.add_edge("guardrail_blocked", END)


# ---------------------------------------------------------------------
# PostgreSQL checkpointing
# ---------------------------------------------------------------------

_connection = psycopg.connect(
    DATABASE_URL,
    autocommit=True,
    prepare_threshold=0,
    row_factory=dict_row,
)
_checkpointer = PostgresSaver(_connection)
_checkpointer.setup()

travel_graph = workflow.compile(checkpointer=_checkpointer)


# ---------------------------------------------------------------------
# FastAPI-facing helpers
# ---------------------------------------------------------------------

def _get_interrupt_payload(result: dict[str, Any]) -> dict[str, Any] | None:
    interrupts = result.get("__interrupt__", [])
    if not interrupts:
        return None
    first = interrupts[0]
    payload = getattr(first, "value", first)
    return payload if isinstance(payload, dict) else {"value": payload}


def _serialize_result(result: dict[str, Any], thread_id: str) -> dict[str, Any]:
    interrupt_payload = _get_interrupt_payload(result)
    messages = result.get("messages", [])
    last_message = messages[-1].content if messages else ""

    if interrupt_payload:
        answer = interrupt_payload.get("draft_itinerary") or result.get("itinerary", "")
    else:
        answer = result.get("final_response") or last_message

    return {
        "thread_id": thread_id,
        "answer": answer,
        "requires_approval": interrupt_payload is not None,
        "approval_request": (
            interrupt_payload.get("approval_request", "")
            if interrupt_payload
            else result.get("approval_request", "")
        ),
        "flight_results": result.get("flight_results", ""),
        "hotel_results": result.get("hotel_results", ""),
        "weather_results": result.get("weather_results", ""),
        "budget_results": result.get("budget_results", ""),
        "itinerary": (
            interrupt_payload.get("draft_itinerary", "")
            if interrupt_payload
            else result.get("itinerary", "")
        ),
        "selected_agents": result.get("selected_agents", []),
        "trip_constraints": result.get("trip_constraints", {}),
        "supervisor_reasoning": result.get("supervisor_reasoning", ""),
        "guardrail_allowed": result.get("guardrail_allowed", True),
        "guardrail_reason": result.get("guardrail_reason", ""),
        "approved": result.get("approved"),
        "human_feedback": result.get("human_feedback", ""),
        "llm_calls": result.get("llm_calls", 0),
    }


def run_travel_agent(user_input: str, thread_id: str | None = None) -> dict[str, Any]:
    """Start a new plan and pause at the human-review step."""
    user_input = user_input.strip()
    if not user_input:
        raise ValueError("Travel request cannot be empty.")

    thread_id = thread_id or f"trip_{uuid.uuid4().hex}"
    config = {"configurable": {"thread_id": thread_id}}

    result = travel_graph.invoke(
        {
            "messages": [HumanMessage(content=user_input)],
            "user_query": user_input,
            "guardrail_allowed": False,
            "guardrail_reason": "",
            "selected_agents": [],
            "trip_constraints": _empty_constraints(),
            "supervisor_reasoning": "",
            "flight_results": "",
            "hotel_results": "",
            "weather_results": "",
            "budget_results": "",
            "itinerary": "",
            "approval_request": "",
            "approved": False,
            "human_feedback": "",
            "final_response": "",
            "llm_calls": 0,
        },
        config=config,
    )
    return _serialize_result(result, thread_id)


def resume_travel_agent(
    thread_id: str,
    approved: bool,
    feedback: str = "",
) -> dict[str, Any]:
    """Resume a paused graph after an explicit approve/revise decision."""
    if not thread_id:
        raise ValueError("thread_id is required to resume a travel plan.")
    if not approved and not feedback.strip():
        raise ValueError("Revision feedback is required when the draft is not approved.")

    config = {"configurable": {"thread_id": thread_id}}
    snapshot = travel_graph.get_state(config)
    if not snapshot or not snapshot.tasks:
        raise ValueError("No pending human approval was found for this thread.")

    result = travel_graph.invoke(
        Command(resume={"approved": approved, "feedback": feedback.strip()}),
        config=config,
    )
    return _serialize_result(result, thread_id)
