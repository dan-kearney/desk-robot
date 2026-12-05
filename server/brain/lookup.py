"""Finding things out: the weather where you are, and anything else on the web.

  weather   Open-Meteo (free, no key), for the place set in the dashboard's weather settings (the one the robot's
            clock screen shows), in its units: now, today, tomorrow or the next few days.
  look_up   a web search by Claude: Anthropic's own web search tool, run on Anthropic's servers. One small call to
            LOOKUP_MODEL with the question; it searches (up to LOOKUP_MAX_SEARCHES times), reads the results and
            writes a short answer, which goes back to Rocky to say in his own words. Needs an Anthropic key: the
            brain's own (LLM_API_KEY with LLM_BASE_URL at api.anthropic.com) or ANTHROPIC_API_KEY. Each search is
            billed by Anthropic on top of the tokens.

Both are plain blocking functions, run on the brain's thread like the computer abilities (computer.py), and return
the text the model is told. Nothing here can change anything: they only read.
"""

from __future__ import annotations

import datetime
import json
import os
import urllib.error
import urllib.parse
import urllib.request

from . import config

# ── weather ──────────────────────────────────────────────────────────────────────────────────────────────────────

WEATHER_TOOL = {
    "type": "function",
    "function": {
        "name": "weather",
        "description": (
            "The weather where your human lives: right now, today, tomorrow, or the next few days. Use it for any "
            "question about the weather, temperature, rain, wind or whether to take a coat. Say nothing before it."
        ),
        "parameters": {
            "type": "object",
            "properties": {"when": {"type": "string", "enum": ["now", "today", "tomorrow", "week"]}},
            "required": ["when"],
        },
    },
}

# WMO weather codes (Open-Meteo's weather_code), in words.
WMO = {0: "clear sky", 1: "mainly clear", 2: "partly cloudy", 3: "overcast", 45: "fog", 48: "freezing fog",
       51: "light drizzle", 53: "drizzle", 55: "heavy drizzle", 56: "freezing drizzle", 57: "freezing drizzle",
       61: "light rain", 63: "rain", 65: "heavy rain", 66: "freezing rain", 67: "freezing rain",
       71: "light snow", 73: "snow", 75: "heavy snow", 77: "snow grains", 80: "light showers", 81: "showers",
       82: "violent showers", 85: "snow showers", 86: "heavy snow showers", 95: "thunderstorms",
       96: "thunderstorms with hail", 99: "thunderstorms with hail"}

place: dict = {}     # the weather settings (main.py's apply_settings keeps this current)


def _get(url: str, timeout: float = 6.0) -> dict:
    with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "desk-robot"}),
                                timeout=timeout) as r:
        return json.loads(r.read().decode())


def weather(args: dict, fetch=_get) -> str:
    lat, lon = place.get("lat"), place.get("lon")
    if lat is None or lon is None:
        return ("You don't know where your human lives: no location is set. Tell them to pick one in the "
                "dashboard's weather settings.")
    when = str(args.get("when") or "now")
    f = place.get("units") == "f"
    q = {"latitude": f"{lat:.2f}", "longitude": f"{lon:.2f}", "timezone": "auto", "forecast_days": 7,
         "current": "temperature_2m,apparent_temperature,weather_code,wind_speed_10m,precipitation",
         "daily": "weather_code,temperature_2m_max,temperature_2m_min,precipitation_probability_max,wind_speed_10m_max",
         "temperature_unit": "fahrenheit" if f else "celsius", "wind_speed_unit": "mph"}
    try:
        d = fetch("https://api.open-meteo.com/v1/forecast?" + urllib.parse.urlencode(q))
    except (urllib.error.URLError, OSError, ValueError) as e:
        return f"The weather service didn't answer ({e}). Say you can't get the weather right now."
    deg = "°F" if f else "°C"
    where = place.get("location") or "your human's place"
    days = d.get("daily", {})

    def day(i: int, name: str) -> str:
        try:
            return (f"{name}: {WMO.get(days['weather_code'][i], 'mixed')}, high {round(days['temperature_2m_max'][i])}"
                    f"{deg}, low {round(days['temperature_2m_min'][i])}{deg}, "
                    f"{days['precipitation_probability_max'][i]}% chance of rain, wind up to "
                    f"{round(days['wind_speed_10m_max'][i])} mph")
        except (KeyError, IndexError, TypeError):
            return f"{name}: no forecast"

    parts = []
    if when in ("now", "today"):
        c = d.get("current", {})
        if c:
            parts.append(f"Now: {WMO.get(c.get('weather_code'), 'mixed')}, {round(c['temperature_2m'])}{deg} "
                         f"(feels like {round(c['apparent_temperature'])}{deg}), wind {round(c['wind_speed_10m'])} mph")
        parts.append(day(0, "Today"))
    elif when == "tomorrow":
        parts.append(day(1, "Tomorrow"))
    else:
        names = days.get("time") or []
        for i in range(min(7, len(names))):
            name = "Today" if i == 0 else datetime.date.fromisoformat(names[i]).strftime("%A")
            parts.append(day(i, name))
    return f"Weather in {where}. " + ". ".join(parts) + ". Tell your human the useful part, briefly, in your words."


# ── look_up: web search ──────────────────────────────────────────────────────────────────────────────────────────

LOOKUP_TOOL = {
    "type": "function",
    "function": {
        "name": "look_up",
        "description": (
            "Search the internet and read the answer: news, sports results, prices, opening times, facts that may "
            "have changed, anything you don't know or that is newer than what you know. You get the answer back to "
            "tell your human (this is not search_web, which only opens a search on their screen). Before using it "
            "say at most three words, like \"I look.\" or \"Rocky check.\", never why you're looking it up."
        ),
        "parameters": {
            "type": "object",
            "properties": {"question": {"type": "string",
                                        "description": "the question, complete and specific, in plain English"}},
            "required": ["question"],
        },
    },
}

_client = None


def key() -> str:
    """The Anthropic key to search with: ANTHROPIC_API_KEY, or the brain's own key when it talks to Anthropic."""
    if os.environ.get("ANTHROPIC_API_KEY"):
        return os.environ["ANTHROPIC_API_KEY"]
    if "anthropic.com" in config.LLM_BASE_URL:
        return os.environ.get("LLM_API_KEY", "")
    return ""


def available() -> bool:
    if not key():
        return False
    try:
        import anthropic  # noqa: F401
    except ImportError:
        return False
    return True


def model() -> str:
    if config.LOOKUP_MODEL:
        return config.LOOKUP_MODEL
    return config.MODEL if config.MODEL.startswith("claude-") else "claude-haiku-5-5"


def _get_client():
    global _client
    if _client is None:
        import anthropic
        _client = anthropic.Anthropic(api_key=key(), timeout=config.LOOKUP_TIMEOUT, max_retries=1)
    return _client


def _location() -> dict | None:
    """Roughly where your human is, so "near me" and local news make sense: the weather settings' place."""
    label = place.get("location") or ""
    if not label:
        return None
    bits = [b.strip() for b in label.split(",") if b.strip()]
    loc = {"type": "approximate", "city": bits[0][:60]}
    try:
        loc["timezone"] = str(datetime.datetime.now().astimezone().tzinfo.key)   # zoneinfo name, when there is one
    except AttributeError:
        pass
    return loc


def answer_text(content: list) -> str:
    """The answer: the text after the last search result (before it, the model only says what it's about to do)."""
    last = -1
    for i, b in enumerate(content):
        if getattr(b, "type", "") == "web_search_tool_result":
            last = i
    return "".join(getattr(b, "text", "") for b in content[last + 1:] if getattr(b, "type", "") == "text").strip()


def look_up(args: dict) -> str:
    question = " ".join(str(args.get("question") or "").split())[:500]
    if not question:
        return "Say what to look up."
    if not available():
        return ("You can't search the internet: it needs an Anthropic key (LLM_API_KEY with Anthropic, or "
                "ANTHROPIC_API_KEY) and the anthropic package (pip install -r requirements.txt). Say so.")
    import anthropic
    tool = {"type": "web_search_20250305", "name": "web_search", "max_uses": config.LOOKUP_MAX_SEARCHES}
    loc = _location()
    if loc:
        tool["user_location"] = loc
    today = datetime.date.today().strftime("%A %d %B %Y")
    print(f"look_up: {question}")
    try:
        r = _get_client().messages.create(
            model=model(), max_tokens=1024, thinking={"type": "disabled"},
            system=(f"Today is {today}. Search the web and answer the question in at most three short plain "
                    "sentences, to be read aloud: the facts, with numbers and dates where they matter. If the "
                    "results don't settle it, say what they do show and that it isn't certain. No markdown, no "
                    "links, no preamble."),
            tools=[tool], messages=[{"role": "user", "content": question}])
    except anthropic.AuthenticationError:
        return "The internet search refused your key. Say you can't search right now."
    except anthropic.RateLimitError:
        return "The internet search is busy (rate limited). Say to try again in a minute."
    except anthropic.APIStatusError as e:
        return f"The internet search failed (error {e.status_code}). Say you can't search right now."
    except anthropic.APIConnectionError:
        return "The internet search couldn't be reached. Say you can't search right now."
    if r.stop_reason == "refusal":
        return "The search declined that question. Say you can't look that up."
    text = answer_text(r.content)
    searches = getattr(getattr(r.usage, "server_tool_use", None), "web_search_requests", 0)
    print(f"look_up: {searches} search(es), {r.usage.input_tokens} tokens in → {text[:160]}")
    if not text:
        return "The search found nothing useful. Say you couldn't find it."
    return (f"From an internet search just now: {text[:1200]} Tell your human the answer in your own words, "
            "briefly. Don't mention searching or sources unless asked.")
