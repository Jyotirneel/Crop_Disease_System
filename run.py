import sys, argparse
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

def main():
    parser = argparse.ArgumentParser(description="CropSense AI Server")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", default=8000, type=int)
    parser.add_argument("--no-reload", action="store_true")
    args = parser.parse_args()

    print("\n" + "="*55)
    print("  🌾 CropSense AI — Crop Disease Detection System")
    print("="*55)
    print(f"  Frontend : http://localhost:{args.port}")
    print(f"  API Docs : http://localhost:{args.port}/docs")
    print(f"  Health   : http://localhost:{args.port}/api/health")
    print("="*55 + "\n")

    try:
        import uvicorn
        uvicorn.run(
            "backend.api.main:app",
            host=args.host,
            port=args.port,
            reload=not args.no_reload,
            log_level="info"
        )
    except ImportError:
        print("[ERROR] uvicorn not installed. Run: pip install uvicorn[standard]")
        sys.exit(1)
    except KeyboardInterrupt:
        print("\n[Stopped] Server shut down cleanly.")

if __name__ == "__main__":
    main()
