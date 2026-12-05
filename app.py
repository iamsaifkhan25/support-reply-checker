"""Support Reply Checker - local server.

Run:  python app.py            (then open http://127.0.0.1:8000)
      python app.py --port 8123
      python app.py --ai         (also offer the AI check; needs requirements-ai.txt
                                  and ANTHROPIC_API_KEY)

Standard library only (the AI check additionally needs the `anthropic` package).
Serves the page from ./static and three JSON endpoints:
  GET  /api/sample  -> sample article versions and saved replies
  GET  /api/config  -> which checkers are available
  POST /api/check   -> results from the chosen checker ("checker": "local" | "ai")
"""

from __future__ import annotations

import argparse
import json
import mimetypes
import sys
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from checker import AIConfig, Article, CheckerRegistry, CheckerUnavailable, Reply

ROOT = Path(__file__).resolve().parent
STATIC_DIR = ROOT / "static"
SAMPLE_FILE = ROOT / "data" / "sample.json"
MAX_BODY = 1_000_000

# Windows sometimes maps .js/.css to odd types via the registry; pin them.
mimetypes.add_type("application/javascript", ".js")
mimetypes.add_type("text/css", ".css")


def load_sample() -> dict:
    return json.loads(SAMPLE_FILE.read_text(encoding="utf-8"))


def run_check(payload: dict, registry: CheckerRegistry | None = None) -> dict:
    """Validate a request body and run the chosen checker. Raises ValueError on bad input."""
    registry = registry or CheckerRegistry()
    try:
        previous = Article(str(payload["previous"]["version"]), str(payload["previous"]["text"]))
        current = Article(str(payload["current"]["version"]), str(payload["current"]["text"]))
        replies = [
            Reply(str(r.get("id") or f"reply-{i + 1}"), str(r["text"]))
            for i, r in enumerate(payload["replies"])
            if str(r.get("text", "")).strip()
        ]
    except (KeyError, TypeError, AttributeError) as exc:
        raise ValueError(f"Missing or invalid field: {exc}") from exc
    name = payload.get("checker") if isinstance(payload, dict) else None
    try:
        checker = registry.get(str(name) if name else None)
    except CheckerUnavailable as exc:
        raise ValueError(str(exc)) from exc
    results = checker.check(previous, current, replies)
    data = {"source": checker.source, "results": [r.to_dict() for r in results]}
    model = getattr(getattr(checker, "model", None), "name", None)
    if model:
        data["model"] = model
    return data


class Handler(BaseHTTPRequestHandler):
    server_version = "SupportReplyChecker/2"

    def log_message(self, fmt, *args):  # keep the console quiet
        pass

    def _send(self, status: int, body: bytes, content_type: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _send_json(self, status: int, data: dict) -> None:
        body = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self._send(status, body, "application/json; charset=utf-8")

    def do_GET(self):
        path = self.path.split("?", 1)[0]
        if path == "/api/sample":
            return self._send_json(HTTPStatus.OK, load_sample())
        if path == "/api/config":
            registry = self.server.registry
            return self._send_json(HTTPStatus.OK, {"checkers": registry.options(), "default": registry.default})
        if path == "/":
            path = "/index.html"
        target = (STATIC_DIR / path.lstrip("/")).resolve()
        if STATIC_DIR not in target.parents or not target.is_file():
            return self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})
        ctype = mimetypes.guess_type(target.name)[0] or "application/octet-stream"
        if ctype.startswith("text/") or ctype == "application/javascript":
            ctype += "; charset=utf-8"
        self._send(HTTPStatus.OK, target.read_bytes(), ctype)

    def do_POST(self):
        if self.path.split("?", 1)[0] != "/api/check":
            return self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})
        length = int(self.headers.get("Content-Length") or 0)
        if length <= 0 or length > MAX_BODY:
            return self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Request body missing or too large"})
        try:
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
            return self._send_json(HTTPStatus.OK, run_check(payload, self.server.registry))
        except (ValueError, UnicodeDecodeError) as exc:
            return self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})


def make_server(host: str = "127.0.0.1", port: int = 8000,
                registry: CheckerRegistry | None = None) -> ThreadingHTTPServer:
    server = ThreadingHTTPServer((host, port), Handler)
    server.registry = registry or CheckerRegistry(AIConfig.from_env())
    return server


def main() -> None:
    parser = argparse.ArgumentParser(description="Support Reply Checker (local)")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--ai", action="store_true", help="offer the AI check (same as CHECKER_AI=1)")
    parser.add_argument("--model", help="model for the AI check (default: CHECKER_MODEL or claude-opus-5-5)")
    parser.add_argument("--effort", choices=["low", "medium", "high", "xhigh", "max"],
                        help="effort for the AI check (default: CHECKER_EFFORT or high)")
    args = parser.parse_args()
    config = AIConfig.from_env()
    if args.ai:
        config.enabled = True
    if args.model:
        config.model = args.model
    if args.effort:
        config.effort = args.effort
    registry = CheckerRegistry(config)
    try:
        server = make_server(port=args.port, registry=registry)
    except OSError as exc:
        sys.exit(f"Could not start on port {args.port} ({exc}). Try: python app.py --port 8123")
    print(f"Support Reply Checker running at http://127.0.0.1:{args.port}  (Ctrl+C to stop)")
    reason = registry.ai_unavailable_reason()
    if reason:
        print(f"AI check: unavailable. {reason}")
    else:
        print(f"AI check: on, model {config.model}, effort {config.effort}. Each check calls the API (billed).")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
