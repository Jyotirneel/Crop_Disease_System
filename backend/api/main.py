"""
FastAPI Application — All API Endpoints
"""
import sys, uuid, time
from pathlib import Path
from typing import Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.append(str(PROJECT_ROOT))

from fastapi import FastAPI, File, UploadFile, HTTPException, Request, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles

from config.settings import (
    API_TITLE, API_VERSION, API_DESCRIPTION,
    ALLOWED_EXTENSIONS, MAX_FILE_SIZE_MB
)
from backend.services.ml_service import inference_service
from backend.services.location_service import get_full_location_analysis
from data.datasets.crop_knowledge_base import CROP_DATABASE, DISEASE_DATABASE

# ── App setup ─────────────────────────────────────────────
app = FastAPI(
    title=API_TITLE,
    version=API_VERSION,
    description=API_DESCRIPTION,
    docs_url="/docs",
    redoc_url="/redoc"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"]
)

frontend_dir = PROJECT_ROOT / "frontend"
if (frontend_dir / "static").exists():
    app.mount("/static", StaticFiles(directory=str(frontend_dir / "static")), name="static")

# ── Helpers ───────────────────────────────────────────────
def validate_image(file: UploadFile):
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in ALLOWED_EXTENSIONS:
        raise HTTPException(400, f"Unsupported file type '{suffix}'. "
                                 f"Allowed: {', '.join(ALLOWED_EXTENSIONS)}")

async def read_image(file: UploadFile) -> bytes:
    validate_image(file)
    content = await file.read()
    if len(content) / (1024 * 1024) > MAX_FILE_SIZE_MB:
        raise HTTPException(413, f"File too large. Max: {MAX_FILE_SIZE_MB} MB.")
    return content

def get_client_ip(request: Request) -> str:
    fwd = request.headers.get("X-Forwarded-For")
    if fwd:
        return fwd.split(",")[0].strip()
    return request.client.host if request.client else "127.0.0.1"

# ── Routes ────────────────────────────────────────────────

@app.get("/", include_in_schema=False)
async def root():
    idx = PROJECT_ROOT / "frontend" / "templates" / "index.html"
    if idx.exists():
        return FileResponse(str(idx))
    return JSONResponse({"message": f"{API_TITLE} is running. Visit /docs"})


@app.get("/api/health", tags=["System"])
async def health():
    """Server health check."""
    return JSONResponse({
        "status":  "healthy",
        "version": API_VERSION,
        "models_loaded": {
            "crop_classifier":  inference_service.crop_model is not None,
            "disease_detector": inference_service.disease_model is not None
        },
        "timestamp": time.time()
    })


@app.post("/api/analyze", tags=["Analysis"])
async def analyze(
    request: Request,
    file: UploadFile = File(...),
    override_ip: Optional[str] = Query(None, description="Override IP for testing")
):
    """
    Full crop analysis — runs all 6 modules in one call:
    crop ID, disease detection, quality, location, climate, crop info.
    """
    start       = time.time()
    image_bytes = await read_image(file)

    # ML analysis
    ml        = inference_service.analyze_image(image_bytes)
    crop_name = ml["crop"]["crop_name"]

    # Location + climate
    ip           = override_ip or get_client_ip(request)
    loc_analysis = get_full_location_analysis(ip, crop_name)

    loc  = loc_analysis["location"]
    wx   = loc_analysis["weather"]
    suit = loc_analysis["suitability"]
    dis  = ml["disease"]
    qi   = ml["quality"]
    ci   = ml["crop_info"]

    return JSONResponse({
        "request_id":          str(uuid.uuid4())[:8],
        "processing_time_s":   round(time.time() - start, 2),

        # Crop
        "crop_name":           crop_name,
        "crop_confidence":     ml["crop"]["confidence"],
        "crop_alternatives":   ml["crop"]["top_predictions"],

        # Quality
        "quality":             qi["quality"],
        "quality_score":       qi["quality_score"],
        "quality_explanation": qi["explanation"],

        # Disease
        "disease_detected":     dis["disease_detected"],
        "disease_name":         dis["disease_name"],
        "disease_confidence":   dis["confidence"],
        "disease_pathogen":     dis["pathogen"],
        "disease_symptoms":     dis["symptoms"],
        "recommended_medicine": dis["recommended_medicine"],
        "prevention":           dis["prevention"],
        "disease_severity":     dis["severity"],

        # Location
        "location_detected": {
            "ip_address": loc["ip_address"],
            "country":    loc["country"],
            "state":      loc["state"],
            "city":       loc["city"],
            "latitude":   loc["latitude"],
            "longitude":  loc["longitude"],
            "timezone":   loc["timezone"]
        },

        # Climate
        "climate_analysis": {
            "current_temperature": f"{wx['temperature_c']}°C",
            "current_humidity":    f"{wx['humidity_pct']}%",
            "weather_condition":   wx["condition"],
            "ideal_temperature":   suit["ideal_temperature"],
            "ideal_humidity":      suit["ideal_humidity"],
            "ideal_soil":          suit["ideal_soil"],
            "region_soil":         suit["region_soil"],
            "soil_match":          suit["soil_match"],
            "temperature_match":   suit["temperature_match"],
            "humidity_match":      suit["humidity_match"],
            "region_suitable":     suit["region_suitable"],
            "suitability_score":   suit["suitability_score"],
            "reason":              suit["reason"],
            "score_breakdown":     suit["score_breakdown"]
        },

        # Crop profile
        "crop_info": {
            "scientific_name":   ci.get("scientific_name"),
            "ideal_temperature": ci.get("ideal_temperature"),
            "ideal_soil":        ci.get("ideal_soil"),
            "water_requirement": ci.get("water_requirement"),
            "growth_duration":   ci.get("growth_duration"),
            "best_regions":      ci.get("best_regions", []),
            "description":       ci.get("description")
        }
    })


@app.post("/api/predict/crop", tags=["Prediction"])
async def predict_crop(file: UploadFile = File(...)):
    """Identify crop type only."""
    image_bytes = await read_image(file)
    return JSONResponse(inference_service.predict_crop(image_bytes))


@app.post("/api/predict/disease", tags=["Prediction"])
async def predict_disease(
    file: UploadFile = File(...),
    crop_name: Optional[str] = Query(None)
):
    """Detect disease only."""
    image_bytes = await read_image(file)
    return JSONResponse(inference_service.predict_disease(image_bytes, crop_name))


@app.get("/api/crops", tags=["Knowledge Base"])
async def list_crops():
    """List all crops in the knowledge base."""
    return JSONResponse({
        "total": len(CROP_DATABASE),
        "crops": [
            {
                "name":              n,
                "scientific_name":   v["scientific_name"],
                "ideal_temperature": f"{v['ideal_temperature_min']}–{v['ideal_temperature_max']}°C",
                "growth_duration":   v["growth_duration_days"],
                "description":       v["description"]
            }
            for n, v in CROP_DATABASE.items()
        ]
    })


@app.get("/api/crops/{name}", tags=["Knowledge Base"])
async def get_crop(name: str):
    """Get full profile for one crop."""
    match = next((k for k in CROP_DATABASE if k.lower() == name.lower()), None)
    if not match:
        raise HTTPException(404, f"Crop '{name}' not found. "
                                 f"Available: {list(CROP_DATABASE.keys())}")
    return JSONResponse({"crop": match, **CROP_DATABASE[match]})


@app.get("/api/diseases", tags=["Knowledge Base"])
async def list_diseases():
    """List all diseases in the knowledge base."""
    return JSONResponse({
        "total": len(DISEASE_DATABASE),
        "diseases": [
            {
                "disease_name": n,
                "crop":         v["crop"],
                "pathogen":     v["pathogen"],
                "severity":     v["severity"]
            }
            for n, v in DISEASE_DATABASE.items()
        ]
    })


if __name__ == "__main__":
    import uvicorn
    from config.settings import HOST, PORT, DEBUG
    uvicorn.run("backend.api.main:app", host=HOST, port=PORT, reload=DEBUG)