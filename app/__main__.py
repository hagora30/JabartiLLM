"""python -m app [--mock] [--host 127.0.0.1] [--port 8000]"""
import argparse
import os

import uvicorn


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the Jabarti web app.")
    parser.add_argument("--mock", action="store_true", help="UI development only: placeholder backend, no model")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    if args.mock:
        os.environ["JABARTI_MOCK"] = "1"
    uvicorn.run("app.backend.main:app", host=args.host, port=args.port)


if __name__ == "__main__":
    main()
