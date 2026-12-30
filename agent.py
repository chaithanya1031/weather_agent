import hashlib
import json
import os
import time
from email.header import Header

import requests
from dotenv import load_dotenv
from google import genai
from pydantic import BaseModel

load_dotenv()

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
STATE_FILE = os.path.join(BASE_DIR, "state.json")

# Reads from GitHub Secrets/env when live, falls back to defaults locally
NTFY_TOPIC = os.environ.get("NTFY_TOPIC", "weather_alert")
GEMINI_MODEL = "gemini-3.5-flash-lite"

client = genai.Client()

WEATHER_LABELS = {
    0: "Clear sky", 1: "Mainly clear", 2: "Partly cloudy", 3: "Overcast",
    45: "Fog", 51: "Light drizzle", 61: "Rain", 63: "Moderate rain",
    65: "Heavy rain", 80: "Rain showers", 95: "Thunderstorm",
}

class AgentDecision(BaseModel):
    should_notify: bool
    title: str
    message: str
    reason: str

def send_notification(title, message):
    safe_title = Header(title, "utf-8").encode()
    r = requests.post(
        f"https://ntfy.sh/{NTFY_TOPIC}",
        data=message.encode("utf-8"),
        headers={"Title": safe_title, "Priority": "high"},
        timeout=10,
    )
    r.raise_for_status()
    print(f"[{title}]\n{message}\n")

def get_current_location():
    # If LAT/LON are set (e.g. in GitHub Actions), use those instead of server IP
    env_lat = os.environ.get("LAT")
    env_lon = os.environ.get("LON")
    if env_lat and env_lon:
        place = os.environ.get("PLACE_NAME", "Surampalem, Andhra Pradesh")
        return place, float(env_lat), float(env_lon)

    # Local fallback: auto-detect via your machine's IP
    r = requests.get("http://ip-api.com/json/?fields=status,city,regionName,lat,lon", timeout=10)
    r.raise_for_status()
    data = r.json()
    if data.get("status") != "success":
        raise RuntimeError("Could not detect current location")
    place = f"{data['city']}, {data['regionName']}".strip(", ")
    return place, float(data["lat"]), float(data["lon"])

def get_weather(lat, lon):
    url = (
        "https://api.open-meteo.com/v1/forecast"
        f"?latitude={lat}&longitude={lon}"
        "&current=temperature_2m,apparent_temperature,relative_humidity_2m,rain,weather_code,wind_speed_10m,surface_pressure"
    )
    r = requests.get(url, timeout=10)
    r.raise_for_status()
    return r.json()["current"]

def compute_deltas(current, previous):
    if not previous:
        return {}
    keys = ["temperature_2m", "apparent_temperature", "relative_humidity_2m", "wind_speed_10m", "surface_pressure", "rain"]
    deltas = {}
    for k in keys:
        if current.get(k) is not None and previous.get(k) is not None:
            deltas[k] = round(current[k] - previous[k], 2)
    return deltas

def ask_agent_llm(payload):
    system_instruction = (
        "You are a warm, attentive personal travel and weather agent—like a sharp human assistant "
        "who genuinely cares about the user's comfort and safety. Do NOT use rigid rulebook templates "
        "or robotic parameter dumps. Look at the current weather, previous place/weather, and deltas. "
        "Notify when the user moved to a new place with a noticeably different feel, when conditions "
        "shift unevenly (sharp swings, heat-plus-humidity stress, sudden gusts, rain starting/stopping), "
        "or when any parameter feels extreme. Give natural, practical suggestions for what to do. "
        "Set should_notify=false if nothing meaningful changed since the last alert."
    )

    response = client.models.generate_content(
        model=GEMINI_MODEL,
        contents=json.dumps(payload, indent=2),
        config={
            "system_instruction": system_instruction,
            "response_mime_type": "application/json",
            "response_schema": AgentDecision,
        },
    )
    return AgentDecision.model_validate_json(response.text)

def load_state():
    if os.path.exists(STATE_FILE):
        with open(STATE_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}

def save_state(state):
    with open(STATE_FILE, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2)

def run_agent():
    state = load_state()
    place, lat, lon = get_current_location()
    current = get_weather(lat, lon)
    code = current.get("weather_code", -1)
    condition = WEATHER_LABELS.get(code, f"Code {code}")

    prev_snapshot = state.get("snapshot")
    payload = {
        "previous": prev_snapshot,
        "current": {
            "place": place,
            "condition": condition,
            "weather_code": code,
            "metrics": current,
        },
        "deltas_from_previous": compute_deltas(
            current, prev_snapshot["metrics"] if prev_snapshot else None
        ),
        "last_notified_at": state.get("last_notified_at"),
        "last_alert_fingerprint": state.get("last_alert_fingerprint"),
    }

    decision = ask_agent_llm(payload)
    fingerprint = hashlib.sha256(
        f"{place}|{code}|{decision.title}|{decision.message}".encode("utf-8")
    ).hexdigest()[:12]

    now = int(time.time())
    cooldown_passed = (now - state.get("last_notified_at", 0)) >= 3600

    if decision.should_notify and (
        fingerprint != state.get("last_alert_fingerprint") or cooldown_passed
    ):
        send_notification(decision.title, decision.message)
        state["last_notified_at"] = now
        state["last_alert_fingerprint"] = fingerprint
    else:
        print(f"Silent check ({place}): {decision.reason}")

    state["snapshot"] = payload["current"]
    save_state(state)

if __name__ == "__main__":
    run_agent()