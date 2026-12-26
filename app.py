"""HTTP API. FastAPI when installed, standard library server otherwise.

Endpoints, same in both modes:
  GET  /health
  GET  /documents
  GET  /eval/summary
  POST /ask   body: {"question": "...", "top_k": 5}

Run: python3 app.py            (stdlib server on port 8000)
     uvicorn app:app --port 8000   (when fastapi and uvicorn installed)
"""

from __future__ import annotations

import json
from pathlib import Path

from rag.service import RagService

ROOT = Path(__file__).resolve().parent
service = RagService()


def eval_summary() -> dict:
    path = ROOT / "eval" / "results.json"
    if not path.exists():
        return {"status": "not run yet", "hint": "python3 eval/run_eval.py"}
    data = json.loads(path.read_text(encoding="utf-8"))
    return {"golden_set": data["golden_set"], "hybrid_rerank": {
        k: v for k, v in data["results"]["hybrid_rerank"].items() if k != "failures"
    }}


try:
    from fastapi import FastAPI
    from pydantic import BaseModel

    app = FastAPI(title="RAG Assistant with Evaluation Harness")

    class AskRequest(BaseModel):
        question: str
        top_k: int = 5

    @app.get("/health")
    def health():
        return service.health()

    @app.get("/documents")
    def documents():
        return service.list_documents()

    @app.get("/eval/summary")
    def summary():
        return eval_summary()

    @app.post("/ask")
    def ask(request: AskRequest):
        return service.ask(request.question, top_k=request.top_k)

    HAS_FASTAPI = True
except ImportError:
    app = None
    HAS_FASTAPI = False


def run_stdlib_server(port: int = 8000) -> None:
    from http.server import BaseHTTPRequestHandler, HTTPServer

    class Handler(BaseHTTPRequestHandler):
        def _send(self, payload, status=200):
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/health":
                self._send(service.health())
            elif self.path == "/documents":
                self._send(service.list_documents())
            elif self.path == "/eval/summary":
                self._send(eval_summary())
            else:
                self._send({"error": "not found"}, 404)

        def do_POST(self):
            if self.path != "/ask":
                self._send({"error": "not found"}, 404)
                return
            length = int(self.headers.get("Content-Length", 0))
            try:
                payload = json.loads(self.rfile.read(length) or b"{}")
                question = str(payload["question"])
            except (ValueError, KeyError):
                self._send({"error": "body must be JSON with a question field"}, 422)
                return
            self._send(service.ask(question, top_k=int(payload.get("top_k", 5))))

        def log_message(self, *args):
            pass

    print(f"Serving on http://127.0.0.1:{port} (stdlib server, FastAPI not installed)")
    HTTPServer(("127.0.0.1", port), Handler).serve_forever()


if __name__ == "__main__":
    if HAS_FASTAPI:
        import uvicorn

        uvicorn.run(app, host="127.0.0.1", port=8000)
    else:
        run_stdlib_server()
