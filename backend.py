import asyncio
import operator
import os
import time
import uuid
from typing import Annotated, TypedDict

import certifi
import psycopg
from dotenv import load_dotenv
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage
from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.graph import END, START, StateGraph
from psycopg.rows import dict_row

from mcp_client import (
    aviation_mcp_call,
    extract_destination,
    extract_text,
    forecast_mcp_search,
    gemini_fast_llm,
    gemini_planner_llm,
    groq_fast_llm,
    groq_planner_llm,
    invoke_with_fallback,
    parse_tool_payload,
    tavily_mcp_search,
    weather_mcp_search,
)

load_dotenv()

os.environ["SSL_CERT_FILE"] = certifi.where()
os.environ["REQUESTS_CA_BUNDLE"] = certifi.where()


def get_database_url() -> str:
    database_url = os.getenv("DATABASE_URL")
    if not database_url:
        raise ValueError(
            "DATABASE_URL is missing. Add your PostgreSQL URL to .env."
        )
    if "sslmode=" not in database_url:
        sep = "&" if "?" in database_url else "?"
        database_url = f"{database_url}{sep}sslmode=require"
    return database_url


# =========================
# State
# =========================


class TravelState(TypedDict):
    messages: Annotated[list[AnyMessage], operator.add]
    user_query: str
    destination: str
    flight_results: str
    hotel_results: str
    weather_results: str
    itinerary: str
    llm_calls: int


# =========================
# Prompts
# =========================

FLIGHT_AGENT_PROMPT = """
You are a travel flight expert.

User Query: {query}
Destination: {destination}
Airport API Data: {airport_data}
Airline API Data: {airline_data}

Provide concise bullet points covering:
1. Likely departure & arrival airports
2. Airlines serving this route
3. Typical flight duration
4. Estimated airfare range & peak season warning
5. Practical booking advice
"""


# =========================
# Parallel MCP Research Node (Groq extracts city)
# =========================


def _safe_aviation_summary(label: str, raw: object) -> str:
    parsed = parse_tool_payload(raw)
    if parsed.get("ok") is False:
        return f"{label} restricted/unavailable ({parsed.get('error', 'plan_limit')})"
    return extract_text(raw)[:1500]


async def _gather_trip_data(query: str, destination: str):
    async def fetch_flights_raw():
        try:
            airports, airlines = await asyncio.gather(
                aviation_mcp_call("list_airports"),
                aviation_mcp_call("list_airlines"),
                return_exceptions=True,
            )
            return (
                _safe_aviation_summary("Airports", airports),
                _safe_aviation_summary("Airlines", airlines),
            )
        except Exception as exc:
            return (f"Unavailable: {exc}", f"Unavailable: {exc}")

    async def fetch_hotels():
        try:
            res = await tavily_mcp_search(f"Best hotels in {destination} {query}")
            return extract_text(res)[:2500]
        except Exception as exc:
            return f"Hotel search unavailable: {exc}"

    async def fetch_weather():
        try:
            current, forecast = await asyncio.gather(
                weather_mcp_search(destination),
                forecast_mcp_search(destination),
                return_exceptions=True,
            )
            return (
                f"Current: {extract_text(current)[:1000]}\n"
                f"Forecast: {extract_text(forecast)[:1500]}"
            )
        except Exception as exc:
            return f"Weather unavailable: {exc}"

    return await asyncio.gather(fetch_flights_raw(), fetch_hotels(), fetch_weather())


def research_and_flights_node(state: TravelState):
    t0 = time.perf_counter()
    query = state["user_query"]

    # Task 1 (Groq): Fast destination extraction
    destination = extract_destination(query) or query
    print(f"[timing] groq_extract_destination={destination} ({time.perf_counter() - t0:.2f}s)")

    # Parallel MCP calls: AviationStack + Tavily + Weather
    t1 = time.perf_counter()
    (airport_data, airline_data), hotel_raw, weather_raw = asyncio.run(
        _gather_trip_data(query, destination)
    )
    print(f"[timing] parallel_mcp_gather={time.perf_counter() - t1:.2f}s")

    # Task 2 (Groq): Concise flight guidance
    t2 = time.perf_counter()
    flight_prompt = FLIGHT_AGENT_PROMPT.format(
        query=query,
        destination=destination,
        airport_data=airport_data,
        airline_data=airline_data,
    )
    flight_resp = invoke_with_fallback(
        [
            SystemMessage(content="You are an expert travel flight planner."),
            HumanMessage(content=flight_prompt),
        ],
        primary_llm=groq_fast_llm,
        fallback_llm=gemini_fast_llm,
        task_name="flight_guidance",
    )
    flight_guidance = extract_text(flight_resp.content)
    print(f"[timing] groq_flight_guidance={time.perf_counter() - t2:.2f}s")

    return {
        "destination": destination,
        "flight_results": flight_guidance,
        "hotel_results": hotel_raw,
        "weather_results": weather_raw,
        "llm_calls": state.get("llm_calls", 0) + 2,
    }


# =========================
# Final Synthesis Node (Gemini primary, Groq 120B fallback)
# =========================


def planner_node(state: TravelState):
    t0 = time.perf_counter()
    prompt = f"""
Generate the final travel response for the user.

User Request: {state['user_query']}
Destination: {state['destination']}

Flight Guidance:
{state['flight_results']}

Hotel Search Results:
{state['hotel_results']}

Weather Information:
{state['weather_results']}

Format the final answer clearly using these exact sections:
1. Trip Summary
2. Flight Information (note if live ticket prices are unavailable from the API)
3. Hotel Suggestions
4. Weather Information & Advice
5. Day-by-Day Itinerary
6. Estimated Budget
7. Final Recommendations
"""

    response = invoke_with_fallback(
        [
            SystemMessage(
                content="You are a professional, practical AI travel booking assistant."
            ),
            HumanMessage(content=prompt),
        ],
        primary_llm=gemini_planner_llm,
        fallback_llm=groq_planner_llm,
        task_name="final_planner",
    )
    final_text = extract_text(response.content)
    print(f"[timing] gemini_final_planner={time.perf_counter() - t0:.2f}s")

    return {
        "itinerary": final_text,
        "messages": [AIMessage(content=final_text)],
        "llm_calls": state.get("llm_calls", 0) + 1,
    }


# =========================
# Build Graph & Checkpointer
# =========================

graph = StateGraph(TravelState)
graph.add_node("research_and_flights", research_and_flights_node)
graph.add_node("planner", planner_node)

graph.add_edge(START, "research_and_flights")
graph.add_edge("research_and_flights", "planner")
graph.add_edge("planner", END)

DATABASE_URL = get_database_url()
_conn = psycopg.connect(DATABASE_URL, autocommit=True, row_factory=dict_row)
checkpointer = PostgresSaver(_conn)
checkpointer.setup()

travel_graph = graph.compile(checkpointer=checkpointer)


# =========================
# FastAPI Entrypoint
# =========================


def run_travel_agent(user_input: str, thread_id: str | None = None):
    if not thread_id:
        thread_id = f"user_{uuid.uuid4().hex}"

    t0 = time.perf_counter()
    result = travel_graph.invoke(
        {
            "messages": [HumanMessage(content=user_input)],
            "user_query": user_input,
            "destination": "",
            "flight_results": "",
            "hotel_results": "",
            "weather_results": "",
            "itinerary": "",
            "llm_calls": 0,
        },
        config={"configurable": {"thread_id": thread_id}},
    )
    print(f"[timing] total_run={time.perf_counter() - t0:.2f}s")

    final_answer = extract_text(result["messages"][-1].content)
    return {
        "thread_id": thread_id,
        "answer": final_answer,
        "flight_results": result.get("flight_results", ""),
        "hotel_results": result.get("hotel_results", ""),
        "weather_results": result.get("weather_results", ""),
        "itinerary": result.get("itinerary", ""),
        "llm_calls": result.get("llm_calls", 0),
    }