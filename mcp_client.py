import asyncio
import json
import os
import sys
from pathlib import Path
from typing import Any

import certifi
from dotenv import load_dotenv
from langchain_core.messages import BaseMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_groq import ChatGroq
from langchain_mcp_adapters.client import MultiServerMCPClient

# ==========================================
# Environment configuration
# ==========================================

os.environ["SSL_CERT_FILE"] = certifi.where()
os.environ["REQUESTS_CA_BUNDLE"] = certifi.where()

load_dotenv()

TAVILY_API_KEY = os.getenv("TAVILY_API_KEY")
AVIATION_STACK_API_KEY = os.getenv("AVIATIONSTACK_API_KEY")
OPENWEATHER_API_KEY = os.getenv("OPENWEATHER_API_KEY")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

GROQ_FAST_MODEL = os.getenv("GROQ_FAST_MODEL", "openai/gpt-oss-20b")
GROQ_PLANNER_MODEL = os.getenv("GROQ_PLANNER_MODEL", "openai/gpt-oss-120b")
GEMINI_FAST_MODEL = os.getenv("GEMINI_FAST_MODEL", "gemini-3.5-flash-lite")
GEMINI_PLANNER_MODEL = os.getenv("GEMINI_PLANNER_MODEL", "gemini-3.8-flash")
MCP_TIMEOUT_SECONDS = float(os.getenv("MCP_TIMEOUT_SECONDS", "20"))

PROJECT_DIR = Path(__file__).resolve().parent
WEATHER_SERVER_PATH = PROJECT_DIR / "custom_weather_mcp_server.py"

AVIATION_ENV = os.environ.copy()
AVIATION_ENV["AVIATION_STACK_API_KEY"] = AVIATION_STACK_API_KEY or ""

WEATHER_ENV = os.environ.copy()
WEATHER_ENV["OPENWEATHER_API_KEY"] = OPENWEATHER_API_KEY or ""

if not GROQ_API_KEY:
    raise ValueError(
        "GROQ_API_KEY is missing. Add it to your .env file before starting the app."
    )

if not GEMINI_API_KEY:
    raise ValueError(
        "GEMINI_API_KEY is missing. Add it to your .env file before starting the app."
    )

# ==========================================
# Dedicated Task Models (Groq + Gemini)
# ==========================================

# 1. Groq Fast: Destination extraction & flight guidance
groq_fast_llm = ChatGroq(
    model=GROQ_FAST_MODEL,
    api_key=GROQ_API_KEY,
    temperature=0.1,
    max_tokens=1024,
    timeout=20,
    max_retries=1,
)

# 2. Groq Planner: Backup for heavy synthesis if Gemini hits 503
groq_planner_llm = ChatGroq(
    model=GROQ_PLANNER_MODEL,
    api_key=GROQ_API_KEY,
    temperature=0.3,
    max_tokens=2048,
    timeout=35,
    max_retries=1,
)

# 3. Gemini Fast: Backup for lightweight extraction if Groq hits rate limits
gemini_fast_llm = ChatGoogleGenerativeAI(
    model=GEMINI_FAST_MODEL,
    google_api_key=GEMINI_API_KEY,
    temperature=0.1,
    max_output_tokens=1024,
    timeout=20,
    max_retries=1,
)

# 4. Gemini Planner: Primary model for full itinerary synthesis
gemini_planner_llm = ChatGoogleGenerativeAI(
    model=GEMINI_PLANNER_MODEL,
    google_api_key=GEMINI_API_KEY,
    temperature=0.3,
    max_output_tokens=2048,
    timeout=45,
    max_retries=1,
)

# Alias kept for backward compatibility with any other imports
llm = gemini_planner_llm

# ==========================================
# MCP client configuration
# ==========================================

client = MultiServerMCPClient(
    {
        "tavily": {
            "transport": "streamable_http",
            "url": f"https://mcp.tavily.com/mcp/?tavilyApiKey={TAVILY_API_KEY}",
        },
        "aviationstack": {
            "transport": "stdio",
            "command": "uvx",
            "args": ["aviationstack-mcp"],
            "env": AVIATION_ENV,
        },
        "weather": {
            "transport": "stdio",
            "command": sys.executable,
            "args": [str(WEATHER_SERVER_PATH)],
            "env": WEATHER_ENV,
        },
    }
)

search_tool = None
aviation_tools: dict[str, Any] = {}
weather_tool = None
forecast_tool = None
_mcp_lock = asyncio.Lock()


async def initialize_mcp():
    global search_tool
    if search_tool is not None:
        return
    async with _mcp_lock:
        if search_tool is not None:
            return
        tools = await asyncio.wait_for(
            client.get_tools(server_name="tavily"),
            timeout=MCP_TIMEOUT_SECONDS,
        )
        tools_by_name = {t.name: t for t in tools}
        search_tool = tools_by_name.get("tavily_search")
        if search_tool is None:
            raise RuntimeError(
                f"Tavily MCP missing 'tavily_search'. Available: {list(tools_by_name)}"
            )


async def tavily_mcp_search(query: str):
    await initialize_mcp()
    return await asyncio.wait_for(
        search_tool.ainvoke({"query": query}),
        timeout=MCP_TIMEOUT_SECONDS,
    )


async def initialize_aviation_tools():
    global aviation_tools
    if aviation_tools:
        return
    async with _mcp_lock:
        if aviation_tools:
            return
        tools = await asyncio.wait_for(
            client.get_tools(server_name="aviationstack"),
            timeout=MCP_TIMEOUT_SECONDS,
        )
        aviation_tools = {t.name: t for t in tools}


async def aviation_mcp_call(tool_name: str, tool_args: dict | None = None):
    await initialize_aviation_tools()
    tool = aviation_tools.get(tool_name)
    if tool is None:
        return {"ok": False, "error": f"tool_not_found:{tool_name}"}
    return await asyncio.wait_for(
        tool.ainvoke(tool_args or {}),
        timeout=MCP_TIMEOUT_SECONDS,
    )


async def initialize_weather_tools():
    global weather_tool, forecast_tool
    if weather_tool is not None and forecast_tool is not None:
        return
    async with _mcp_lock:
        if weather_tool is not None and forecast_tool is not None:
            return
        if not WEATHER_SERVER_PATH.exists():
            raise FileNotFoundError(
                f"Weather MCP server file not found: {WEATHER_SERVER_PATH}"
            )
        tools = await asyncio.wait_for(
            client.get_tools(server_name="weather"),
            timeout=MCP_TIMEOUT_SECONDS,
        )
        tools_by_name = {t.name: t for t in tools}
        weather_tool = tools_by_name.get("get_current_weather")
        forecast_tool = tools_by_name.get("get_forecast")


async def weather_mcp_search(city: str):
    await initialize_weather_tools()
    if weather_tool is None:
        return {"ok": False, "error": "weather_tool_missing"}
    return await asyncio.wait_for(
        weather_tool.ainvoke({"city": city}),
        timeout=MCP_TIMEOUT_SECONDS,
    )


async def forecast_mcp_search(city: str):
    await initialize_weather_tools()
    if forecast_tool is None:
        return {"ok": False, "error": "forecast_tool_missing"}
    return await asyncio.wait_for(
        forecast_tool.ainvoke({"city": city}),
        timeout=MCP_TIMEOUT_SECONDS,
    )


# ==========================================
# Helpers & Cross-Provider Invocation
# ==========================================

TRANSIENT_ERRORS = (
    "503",
    "UNAVAILABLE",
    "429",
    "RESOURCE_EXHAUSTED",
    "rate_limit",
    "500",
    "502",
    "504",
    "Timeout",
    "timed out",
)


def extract_text(content: Any) -> str:
    """Normalize LangChain/Gemini/Groq responses into plain text."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict):
                if block.get("type") == "text" and "text" in block:
                    parts.append(str(block["text"]))
                elif "content" in block:
                    parts.append(extract_text(block["content"]))
            else:
                text = getattr(block, "text", None)
                if text:
                    parts.append(str(text))
        return "".join(parts)
    if isinstance(content, dict):
        return json.dumps(content)
    return str(content) if content is not None else ""


def parse_tool_payload(payload: Any) -> dict[str, Any]:
    raw = extract_text(payload).strip()
    if not raw:
        return {"ok": False, "error": "empty_response"}
    try:
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, dict) else {"ok": True, "data": parsed}
    except json.JSONDecodeError:
        return {"ok": True, "raw_text": raw}


def invoke_with_fallback(
    messages: Any,
    primary_llm: Any,
    fallback_llm: Any,
    task_name: str = "llm_call",
) -> BaseMessage:
    try:
        return primary_llm.invoke(messages)
    except Exception as exc:
        msg = str(exc)
        if any(token in msg for token in TRANSIENT_ERRORS):
            print(f"[{task_name}] primary failed ({msg[:120]}), failing over...")
            return fallback_llm.invoke(messages)
        raise


def extract_destination(user_query: str) -> str:
    """Dedicated Groq task: extract destination city with Gemini Lite fallback."""
    prompt = (
        "Return ONLY the destination city name from this travel request. "
        "No punctuation, no extra words.\n"
        f"Request: {user_query}"
    )
    response = invoke_with_fallback(
        prompt,
        primary_llm=groq_fast_llm,
        fallback_llm=gemini_fast_llm,
        task_name="extract_destination",
    )
    return extract_text(getattr(response, "content", response)).strip()