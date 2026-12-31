from datetime import datetime
import requests


# ==========================================
# TOOL 1: GET CURRENT TIME
# ==========================================

def get_current_time():
    """Returns the current date and time."""

    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


# ==========================================
# TOOL 2: GET WEATHER
# ==========================================

def get_weather(city: str):
    """Returns current weather information for a given city."""

    url = f"https://wttr.in/{city}?format=j1"

    response = requests.get(url, timeout=10)
    response.raise_for_status()

    data = response.json()

    current = data["current_condition"][0]

    return {
        "city": city,
        "temperature": current["temp_C"],
        "feels_like": current["FeelsLikeC"],
        "condition": current["weatherDesc"][0]["value"],
        "humidity": current["humidity"],
        "wind_speed": current["windspeedKmph"]
    }


# ==========================================
# TOOL 3: SEARCH KNOWLEDGE BASE (RAG)
# ==========================================

def search_knowledge_base(query: str, top_k: int = 3):
    """Searches the company knowledge base for relevant document chunks."""

    from assistant.doc_search import search_knowledge_base as _search_knowledge_base

    cleaned_query = query.strip()
    if not cleaned_query:
        return {"results": [], "note": "Search query cannot be empty."}

    clamped_top_k = max(1, min(int(top_k), 10))
    return _search_knowledge_base(query=cleaned_query, top_k=clamped_top_k)


# ==========================================
# TOOL DEFINITIONS
# ==========================================

TOOLS = [

    # Get Current Time
    {
        "type": "function",
        "function": {
            "name": "get_current_time",
            "description": "Returns the current date and time.",
            "parameters": {
                "type": "object",
                "properties": {},
                "required": [],
                "additionalProperties": False
            }
        }
    },

    # Get Weather
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Gets current weather information for a given city.",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {
                        "type": "string",
                        "description": "Name of the city, e.g. Pune, Mumbai, London."
                    }
                },
                "required": ["city"],
                "additionalProperties": False
            }
        }
    },

    # Search Knowledge Base
    {
        "type": "function",
        "function": {
            "name": "search_knowledge_base",
            "description": (
                "Searches the internal company knowledge base (covering hiring process, "
                "leave policy, remote work and equipment policy, and expense and travel policy) "
                "for relevant excerpts. Use this whenever the user asks about company policies, "
                "guidelines, benefits, or procedures."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Natural language search query describing the policy or topic to look up."
                    },
                    "top_k": {
                        "type": "integer",
                        "description": "Number of top matching document chunks to return (1-10, default 3).",
                        "minimum": 1,
                        "maximum": 10
                    }
                },
                "required": ["query"],
                "additionalProperties": False
            }
        }
    }

]


# ==========================================
# FUNCTION NAME TO FUNCTION MAPPING
# ==========================================

FUNCTION_NAME_TO_FUNCTION_MAP = {
    "get_current_time": get_current_time,
    "get_weather": get_weather,
    "search_knowledge_base": search_knowledge_base
}
