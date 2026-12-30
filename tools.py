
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
    }

]


# ==========================================
# FUNCTION NAME TO FUNCTION MAPPING
# ==========================================

FUNCTION_NAME_TO_FUNCTION_MAP = {
    "get_current_time": get_current_time,
    "get_weather": get_weather
}
