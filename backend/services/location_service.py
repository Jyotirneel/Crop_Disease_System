"""
Location & Climate Analysis Service
IP geolocation + weather + suitability scoring
"""
import requests, sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent.parent))
from config.settings import GEO_API_URL, WEATHER_API_URL
from data.datasets.crop_knowledge_base import CROP_DATABASE, REGION_SOIL_MAP


def get_location_from_ip(ip_address: str) -> dict:
    private = ("127.", "192.168.", "10.", "172.16.", "::1", "localhost")
    if any(ip_address.startswith(p) for p in private):
        return _default_location(ip_address, "Private IP — using default location")
    try:
        data = requests.get(GEO_API_URL.format(ip=ip_address), timeout=5).json()
        if data.get("status") == "success":
            return {
                "ip_address":   ip_address,
                "country":      data.get("country", "Unknown"),
                "country_code": data.get("countryCode", ""),
                "state":        data.get("regionName", "Unknown"),
                "city":         data.get("city", "Unknown"),
                "latitude":     data.get("lat", 0.0),
                "longitude":    data.get("lon", 0.0),
                "timezone":     data.get("timezone", ""),
                "isp":          data.get("isp", ""),
                "source":       "ip-api.com"
            }
    except Exception as e:
        pass
    return _default_location(ip_address, "Geolocation API unavailable")


def _default_location(ip: str, note: str = "") -> dict:
    return {
        "ip_address": ip, "country": "India", "country_code": "IN",
        "state": "Odisha", "city": "Bhubaneswar",
        "latitude": 20.2961, "longitude": 85.8245,
        "timezone": "Asia/Kolkata", "isp": "Unknown",
        "source": "default_fallback", "note": note
    }


def get_weather_data(city: str, country_code: str = "") -> dict:
    query = f"{city},{country_code}" if country_code else city
    try:
        url  = WEATHER_API_URL.format(city=requests.utils.quote(query))
        data = requests.get(url, timeout=8).json()
        cur  = data.get("current_condition", [{}])[0]
        desc = cur.get("weatherDesc", [{}])
        return {
            "temperature_c": float(cur.get("temp_C", 25)),
            "humidity_pct":  float(cur.get("humidity", 55)),
            "rainfall_mm":   float(cur.get("precipMM", 0)),
            "condition":     desc[0].get("value", "Unknown") if desc else "Unknown",
            "feels_like_c":  float(cur.get("FeelsLikeC", 25)),
            "source":        "wttr.in"
        }
    except Exception as e:
        return _estimate_weather(city, str(e))


def _estimate_weather(city: str, error: str = "") -> dict:
    estimates = {
        "Bhubaneswar": (30, 72), "Odisha":      (30, 70),
        "Mumbai":      (29, 80), "Maharashtra":  (27, 65),
        "Delhi":       (25, 55), "Punjab":       (22, 50),
        "Chennai":     (32, 75), "Kolkata":      (28, 75),
        "Bangalore":   (24, 65), "Hyderabad":    (28, 60),
    }
    key  = next((k for k in estimates if k.lower() in city.lower()), None)
    temp, hum = estimates.get(key, (27, 65))
    return {
        "temperature_c": float(temp), "humidity_pct": float(hum),
        "rainfall_mm": 2.5, "condition": "Estimated",
        "feels_like_c": float(temp),
        "source": "estimated_fallback", "note": error
    }


def analyze_climate_suitability(
    crop_name: str, state: str,
    temperature_c: float, humidity_pct: float
) -> dict:
    info = CROP_DATABASE.get(crop_name)
    if not info:
        return {"region_suitable": False,
                "reason": f"No data for {crop_name}", "suitability_score": 0}

    t_min, t_max = info["ideal_temperature_min"], info["ideal_temperature_max"]
    h_min, h_max = info["ideal_humidity_min"],    info["ideal_humidity_max"]

    temp_ok     = t_min <= temperature_c <= t_max
    humidity_ok = h_min <= humidity_pct  <= h_max

    temp_score = 100 if temp_ok else max(
        0, 100 - abs(temperature_c - (t_min if temperature_c < t_min else t_max)) * 12
    )
    hum_score = 100 if humidity_ok else max(
        0, 100 - min(abs(humidity_pct - h_min), abs(humidity_pct - h_max)) * 2
    )

    region_soil = REGION_SOIL_MAP.get(state, REGION_SOIL_MAP["default"])
    ideal_soils = info.get("ideal_soil", [])
    soil_match  = any(
        s.lower() in region_soil.lower() or region_soil.lower() in s.lower()
        for s in ideal_soils
    )
    soil_score = 100 if soil_match else 50

    suitability_score = round(temp_score * 0.40 + hum_score * 0.30 + soil_score * 0.30, 1)

    reasons = [
        f"Temperature ({temperature_c}°C) {'within' if temp_ok else 'outside'} ideal ({t_min}–{t_max}°C)",
        f"Humidity ({humidity_pct}%) {'within' if humidity_ok else 'outside'} ideal ({h_min}–{h_max}%)",
        f"Soil '{region_soil}' {'matches' if soil_match else 'does not match'} requirements"
    ]

    return {
        "region_suitable":     suitability_score >= 55,
        "suitability_score":   suitability_score,
        "ideal_temperature":   f"{t_min}–{t_max}°C",
        "ideal_humidity":      f"{h_min}–{h_max}%",
        "ideal_soil":          ", ".join(ideal_soils),
        "region_soil":         region_soil,
        "soil_match":          soil_match,
        "temperature_match":   temp_ok,
        "humidity_match":      humidity_ok,
        "recommended_regions": info.get("best_regions", []),
        "reason":              " | ".join(reasons),
        "score_breakdown": {
            "temperature_score": round(temp_score, 1),
            "humidity_score":    round(hum_score, 1),
            "soil_score":        round(soil_score, 1)
        }
    }


def get_full_location_analysis(ip_address: str, crop_name: str) -> dict:
    location    = get_location_from_ip(ip_address)
    weather     = get_weather_data(
        location.get("city", "Bhubaneswar"),
        location.get("country_code", "IN")
    )
    suitability = analyze_climate_suitability(
        crop_name,
        location.get("state", "Odisha"),
        weather["temperature_c"],
        weather["humidity_pct"]
    )
    return {"location": location, "weather": weather, "suitability": suitability}