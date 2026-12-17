"""
weather.py - a complete MCP server built with FastMCP.

It exposes two tools that an AI client (Claude Desktop, an IDE, your own agent)
can call:
  - get_current_weather(city)
  - get_forecast(city, days)

Data comes from Open-Meteo (https://open-meteo.com): free, worldwide, no API key.

Setup:
    pip install "mcp[cli]<2" httpx truststore
    (mcp 2.x renamed FastMCP to MCPServer; this file uses the 1.x name)
    (truststore lets Python trust your company's certificates, like your browser does)

Run / test:
    mcp dev weather.py        # opens the MCP Inspector in your browser
    python weather.py         # runs the server over stdio for a client
"""

import logging
import sys
from typing import Any

# Use the Windows/macOS certificate store so HTTPS works on company networks
# that inspect traffic. Optional: skipped if truststore isn't installed.
try:
    import truststore
    truststore.inject_into_ssl()
except ImportError:
    pass

import httpx
from fastmcp import FastMCP

# Log to stderr (never stdout - stdout carries the MCP protocol messages).
logging.basicConfig(stream=sys.stderr, level=logging.INFO,
                    format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("weather")

# one line: your server exists
mcp = FastMCP("weather")

GEOCODE_URL = "https://geocoding-api.open-meteo.com/v1/search"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
USER_AGENT = "weather-mcp/1.0"

# WMO weather codes -> readable text
WEATHER_CODES = {
    0: "Clear sky", 1: "Mainly clear", 2: "Partly cloudy", 3: "Overcast",
    45: "Fog", 48: "Depositing rime fog",
    51: "Light drizzle", 53: "Moderate drizzle", 55: "Dense drizzle",
    56: "Light freezing drizzle", 57: "Dense freezing drizzle",
    61: "Slight rain", 63: "Moderate rain", 65: "Heavy rain",
    66: "Light freezing rain", 67: "Heavy freezing rain",
    71: "Slight snow", 73: "Moderate snow", 75: "Heavy snow", 77: "Snow grains",
    80: "Slight rain showers", 81: "Moderate rain showers", 82: "Violent rain showers",
    85: "Slight snow showers", 86: "Heavy snow showers",
    95: "Thunderstorm", 96: "Thunderstorm with slight hail", 99: "Thunderstorm with heavy hail",
}


class WeatherAPIError(Exception):
    """Raised when the weather service can't be reached or returns an error."""


# ---------- helpers ----------

async def fetch_json(url: str, params: dict[str, Any]) -> dict[str, Any]:
    """GET a URL and return parsed JSON. Raises WeatherAPIError on failure."""
    headers = {"User-Agent": USER_AGENT}
    # trust_env=True (the default) picks up HTTPS_PROXY / HTTP_PROXY if set.
    async with httpx.AsyncClient(timeout=30.0) as client:
        try:
            response = await client.get(url, params=params, headers=headers)
            response.raise_for_status()
            return response.json()
        except httpx.HTTPStatusError as e:
            log.error("HTTP %s from %s", e.response.status_code, url)
            raise WeatherAPIError(f"Weather service returned HTTP {e.response.status_code}.") from e
        except httpx.RequestError as e:
            log.error("Request to %s failed: %r", url, e)
            raise WeatherAPIError(
                f"Could not reach the weather service ({type(e).__name__}: {e}). "
                "Check your internet connection, proxy (HTTPS_PROXY) or company certificates."
            ) from e
        except ValueError as e:
            log.error("Invalid JSON from %s: %s", url, e)
            raise WeatherAPIError("Weather service sent an invalid response.") from e


async def find_city(city: str) -> dict[str, Any] | None:
    """Turn a city name into its coordinates and display name.

    Returns None if the city doesn't exist. Raises WeatherAPIError on network problems.
    """
    data = await fetch_json(GEOCODE_URL, {"name": city, "count": 1, "format": "json"})
    if not data.get("results"):
        return None
    place = data["results"][0]
    label = ", ".join(p for p in (place.get("name"), place.get("admin1"), place.get("country")) if p)
    return {
        "latitude": place["latitude"],
        "longitude": place["longitude"],
        "label": label,
        "timezone": place.get("timezone", "auto"),
    }


def describe(code: int | None) -> str:
    return WEATHER_CODES.get(code, "Unknown") if code is not None else "Unknown"


# ---------- tools ----------

@mcp.tool()
async def get_current_weather(city: str) -> str:
    """Get the current weather for a city anywhere in the world.

    Args:
        city: City name, e.g. "Chennai" or "London"
    """
    try:
        place = await find_city(city)
        if not place:
            return f"Could not find a city called '{city}'."

        data = await fetch_json(FORECAST_URL, {
            "latitude": place["latitude"],
            "longitude": place["longitude"],
            "timezone": place["timezone"],
            "current": "temperature_2m,apparent_temperature,relative_humidity_2m,"
                       "precipitation,weather_code,wind_speed_10m",
        })
    except WeatherAPIError as e:
        return f"Error: {e}"

    c = data.get("current")
    if not c:
        return "Weather service returned no current conditions."

    return (
        f"Current weather in {place['label']} (as of {c['time']}):\n"
        f"  Conditions:  {describe(c.get('weather_code'))}\n"
        f"  Temperature: {c['temperature_2m']}°C (feels like {c['apparent_temperature']}°C)\n"
        f"  Humidity:    {c['relative_humidity_2m']}%\n"
        f"  Wind:        {c['wind_speed_10m']} km/h\n"
        f"  Rain:        {c['precipitation']} mm"
    )


@mcp.tool()
async def get_forecast(city: str, days: int = 3) -> str:
    """Get a daily weather forecast for a city.

    Args:
        city: City name, e.g. "Mumbai"
        days: Number of days to forecast, 1 to 16 (default 3)
    """
    days = max(1, min(days, 16))
    try:
        place = await find_city(city)
        if not place:
            return f"Could not find a city called '{city}'."

        data = await fetch_json(FORECAST_URL, {
            "latitude": place["latitude"],
            "longitude": place["longitude"],
            "timezone": place["timezone"],
            "forecast_days": days,
            "daily": "weather_code,temperature_2m_max,temperature_2m_min,"
                     "precipitation_probability_max,wind_speed_10m_max",
        })
    except WeatherAPIError as e:
        return f"Error: {e}"

    d = data.get("daily")
    if not d:
        return "Weather service returned no forecast data."

    lines = [f"{days}-day forecast for {place['label']}:"]
    for i, date in enumerate(d["time"]):
        lines.append(
            f"\n{date}: {describe(d['weather_code'][i])}\n"
            f"  High {d['temperature_2m_max'][i]}°C / Low {d['temperature_2m_min'][i]}°C\n"
            f"  Chance of rain: {d['precipitation_probability_max'][i]}%\n"
            f"  Max wind: {d['wind_speed_10m_max'][i]} km/h"
        )
    return "\n".join(lines)


if __name__ == "__main__":
    # stdio transport: the client launches this script and talks over stdin/stdout.
    # Don't print() anything here, or you'll corrupt the protocol messages.
    mcp.run(transport="stdio")