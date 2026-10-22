"""
main.py
=======
Main Entry Point for AEXN AI.
Created by Abdullah Khan Suri.

Supports:
- CLI Interactive Chat: python main.py
- Single Query Execution: python main.py "What is 2 + 3?"
- Web UI Server: python main.py --serve --port 8000
- System Status: python main.py --status
- Tools List: python main.py --tools
"""

import argparse
import json
import sys
from pathlib import Path

# Ensure project root is in python path
ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from axen.core.engine import AEXNEngine
from axen.tools.registry import default_registry
from axen.image.adapter import image_adapter


def show_status() -> dict:
    engine = AEXNEngine()
    param_count = engine.model.get_num_params() if engine.model else 29545472
    return {
        "status": "ready",
        "assistant": "AEXN AI",
        "creator": "Abdullah Khan Suri",
        "model_params": param_count,
        "vocab_size": 4096,
        "context_length": 256,
        "tools": [t["name"] for t in default_registry.list_tools()],
        "image_generation": image_adapter.is_available(),
    }


def run_cli_query(query: str) -> None:
    engine = AEXNEngine()
    res = engine.chat(query)
    print("\n--- AEXN AI Response ---")
    print(f"Answer: {res['answer']}")
    print(f"Source: {res['source']}")
    print(f"Success: {res['success']}")


def run_interactive_chat() -> None:
    engine = AEXNEngine()
    print("=" * 50)
    print("AEXN AI — Interactive Terminal")
    print("Created by Abdullah Khan Suri")
    print("Type 'exit' or 'quit' to terminate.")
    print("=" * 50)

    while True:
        try:
            user_input = input("\nYou: ").strip()
            if not user_input:
                continue
            if user_input.lower() in ("exit", "quit"):
                print("Goodbye!")
                break
            res = engine.chat(user_input)
            print(f"AEXN AI [{res['source']}]: {res['answer']}")
        except (KeyboardInterrupt, EOFError):
            print("\nExiting.")
            break


def run_server(host: str = "127.0.0.1", port: int = 8000) -> None:
    import uvicorn
    print(f"Starting AEXN AI Server on http://{host}:{port} ...")
    uvicorn.run("app.ui.app:app", host=host, port=port, reload=False)


def main():
    parser = argparse.ArgumentParser(description="AEXN AI Assistant Engine")
    parser.add_argument("query", nargs="?", help="Direct query for AEXN AI")
    parser.add_argument("--serve", action="store_true", help="Launch the FastAPI Web Application")
    parser.add_argument("--host", default="127.0.0.1", help="Host address for web server")
    parser.add_argument("--port", type=int, default=8000, help="Port for web server")
    parser.add_argument("--status", action="store_true", help="Print system diagnostics and status")
    parser.add_argument("--tools", action="store_true", help="List registered tools")
    args = parser.parse_args()

    if args.serve:
        run_server(host=args.host, port=args.port)
    elif args.status:
        print(json.dumps(show_status(), indent=2))
    elif args.tools:
        print(json.dumps(default_registry.list_tools(), indent=2))
    elif args.query:
        run_cli_query(args.query)
    else:
        run_interactive_chat()


if __name__ == "__main__":
    main()
