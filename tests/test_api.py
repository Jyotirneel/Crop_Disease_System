"""
API Test Suite
Run: python tests/test_api.py
  or: python -m pytest tests/test_api.py -v
"""
import sys, io
from pathlib import Path
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


def make_test_image() -> bytes:
    try:
        import cv2
        img   = np.zeros((224, 224, 3), dtype=np.uint8)
        img[:,:,1] = 140    # green dominant
        noise = np.random.randint(0, 25, (224, 224, 3), dtype=np.uint8)
        img   = np.clip(img + noise, 0, 255).astype(np.uint8)
        _, buf = cv2.imencode(".jpg", img)
        return buf.tobytes()
    except Exception:
        # Minimal valid JPEG fallback
        return bytes([0xFF,0xD8,0xFF,0xE0,0x00,0x10,0x4A,0x46,0x49,0x46,
                      0x00,0x01,0x01,0x00,0x00,0x01,0x00,0x01,0x00,0x00,0xFF,0xD9])


def run_tests():
    try:
        from fastapi.testclient import TestClient
        from backend.api.main import app
        client = TestClient(app)
    except ImportError:
        print("[SKIP] Install httpx: pip install httpx")
        return

    img   = make_test_image()
    ok, fail = 0, 0

    def test(name, fn):
        nonlocal ok, fail
        try:
            fn()
            print(f"  ✅  {name}")
            ok += 1
        except Exception as e:
            print(f"  ❌  {name}  —  {e}")
            fail += 1

    print("\n" + "="*50)
    print("  CropSense API Tests")
    print("="*50)

    test("GET /api/health",
         lambda: (r := client.get("/api/health"))
                 and r.status_code == 200
                 and r.json()["status"] == "healthy")

    test("GET /api/crops returns 7 crops",
         lambda: (r := client.get("/api/crops"))
                 and r.status_code == 200
                 and r.json()["total"] == 7)

    test("GET /api/crops/Tomato",
         lambda: (r := client.get("/api/crops/Tomato"))
                 and r.status_code == 200
                 and "ideal_soil" in r.json())

    test("GET /api/crops/Banana → 404",
         lambda: client.get("/api/crops/Banana").status_code == 404)

    test("GET /api/diseases",
         lambda: (r := client.get("/api/diseases"))
                 and r.status_code == 200
                 and r.json()["total"] >= 10)

    test("POST /api/predict/crop",
         lambda: (r := client.post("/api/predict/crop",
                  files={"file": ("leaf.jpg", io.BytesIO(img), "image/jpeg")}))
                 and r.status_code == 200
                 and r.json()["crop_name"] in
                 ["Rice","Wheat","Maize","Tomato","Potato","Cotton","Soybean"])

    test("POST /api/predict/disease",
         lambda: (r := client.post("/api/predict/disease",
                  files={"file": ("leaf.jpg", io.BytesIO(img), "image/jpeg")},
                  params={"crop_name": "Tomato"}))
                 and r.status_code == 200
                 and "disease_detected" in r.json())

    def test_full():
        r = client.post("/api/analyze",
                        files={"file": ("crop.jpg", io.BytesIO(img), "image/jpeg")},
                        params={"override_ip": "8.8.8.8"})
        assert r.status_code == 200
        d = r.json()
        for field in ["crop_name","quality","disease_detected",
                      "location_detected","climate_analysis","crop_info"]:
            assert field in d, f"Missing: {field}"
        assert "region_suitable"  in d["climate_analysis"]
        assert "suitability_score" in d["climate_analysis"]

    test("POST /api/analyze (full pipeline)", test_full)

    test("Invalid file type → 400",
         lambda: client.post("/api/predict/crop",
                 files={"file": ("data.txt", io.BytesIO(b"text"), "text/plain")}
                 ).status_code == 400)

    print("="*50)
    print(f"  {ok} passed  |  {fail} failed")
    print("="*50 + "\n")
    return fail == 0


if __name__ == "__main__":
    run_tests()
