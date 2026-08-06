from __future__ import annotations

import argparse
import json
import os
import time
import traceback
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from .orchestrator import DialogueOrchestrator
from .seed import seed_if_empty
from .store import RagStore


def valid_request(payload: dict) -> None:
    required = {"tenant_id", "character_id", "user_id", "session_id", "query"}
    missing = required - payload.keys()
    if missing:
        raise ValueError(f"missing fields: {sorted(missing)}")


class RagHandler(BaseHTTPRequestHandler):
    store: RagStore
    orchestrator: DialogueOrchestrator

    def log_message(self, format: str, *args: object) -> None:
        # Avoid logging user payloads by default.
        print(f"{self.address_string()} - {format % args}")

    def _json(self, status: int, value: dict) -> None:
        body = json.dumps(value, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(body)

    def _html(self, status: int, body: bytes) -> None:
        self.send_response(status)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(body)

    def _body(self) -> dict:
        size = int(self.headers.get("Content-Length", "0"))
        if size > 128_000:
            raise ValueError("request too large")
        raw = self.rfile.read(size)
        return json.loads(raw.decode("utf-8"))

    def _sse_start(self) -> None:
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "keep-alive")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()

    def _sse_event(self, event: str, value: dict) -> None:
        payload = json.dumps(value, ensure_ascii=False)
        self.wfile.write(f"event: {event}\ndata: {payload}\n\n".encode("utf-8"))
        self.wfile.flush()

    def do_OPTIONS(self) -> None:  # noqa: N802
        self.send_response(HTTPStatus.NO_CONTENT)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, DELETE, OPTIONS")
        self.end_headers()

    def do_GET(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        if parsed.path in {"/", "/demo"}:
            self._html(200, Path(__file__).with_name("demo.html").read_bytes())
            return
        if parsed.path == "/health":
            retrieval = self.store.retrieval_status()
            self._json(200, {
                "ok": True,
                "retrieval_mode": retrieval["mode"],
                "embedding_model": retrieval["embedding_model"],
                "embedding_error": retrieval["embedding_error"],
                "memory_policy": "explicit_consent_required",
            })
            return
        if parsed.path == "/v1/memories":
            params = parse_qs(parsed.query)
            needed = ["tenant_id", "character_id", "user_id"]
            if any(not params.get(name) for name in needed):
                self._json(400, {"error": "tenant_id, character_id, user_id are required"})
                return
            memories = self.store.list_memories(params["tenant_id"][0], params["character_id"][0], params["user_id"][0])
            self._json(200, {"memories": memories})
            return
        self._json(404, {"error": "not found"})

    def do_POST(self) -> None:  # noqa: N802
        try:
            payload = self._body()
            if self.path == "/v1/retrieve":
                valid_request(payload)
                result = self.orchestrator.retrieve(payload)
                self._json(200, {
                    "route": result.route,
                    "retrieval_query": result.retrieval_query,
                    "knowledge": result.knowledge,
                    "memories": result.memories,
                    "session_summary": result.session_summary,
                    "recent_turn_count": result.recent_turn_count,
                    "latency_ms": result.latency_ms,
                })
                return
            if self.path == "/v1/chat":
                valid_request(payload)
                self._json(200, self.orchestrator.chat(payload))
                return
            if self.path == "/v1/chat/stream":
                valid_request(payload)
                response = self.orchestrator.chat(payload)
                self._sse_start()
                self._sse_event("retrieval", {
                    "route": response["route"],
                    "retrieval_query": response["retrieval_query"],
                    "latency_ms": response["latency_ms"],
                    "knowledge_count": len(response["knowledge"]),
                    "memory_count": len(response["memories"]),
                })
                for source in response["knowledge"]:
                    self._sse_event("citation", {
                        "chunk_id": source["chunk_id"],
                        "source": source["source_locator"],
                        "evidence_level": source["evidence_level"],
                    })
                if response["memory_candidate"]:
                    self._sse_event("memory_candidate", response["memory_candidate"])
                answer = response["answer"]
                for offset in range(0, len(answer), 18):
                    self._sse_event("text_delta", {"text": answer[offset:offset + 18]})
                self._sse_event("done", {"generator": response["generator"]})
                return
            if self.path == "/v1/session/turn":
                required = {"tenant_id", "character_id", "user_id", "session_id", "user_text", "assistant_text"}
                missing = required - payload.keys()
                if missing:
                    raise ValueError(f"missing fields: {sorted(missing)}")
                # The actual answer has already streamed. Persist the raw turn
                # immediately, then let the single ordered worker refresh its
                # compact session summary without extending turn latency.
                candidate = self.orchestrator.record_turn(payload, defer_summary=True)
                self._json(200, {"recorded": True, "memory_candidate": candidate})
                return
            if self.path == "/v1/memories":
                memory_id = self.store.create_memory_candidate(payload)
                self._json(201, {"memory_id": memory_id, "status": "active" if payload.get("consent") else "pending"})
                return
            if self.path.startswith("/v1/memories/") and self.path.endswith("/confirm"):
                memory_id = self.path.split("/")[3]
                ok = self.store.confirm_memory(memory_id, payload["tenant_id"], payload["user_id"])
                self._json(200 if ok else 404, {"confirmed": ok})
                return
            self._json(404, {"error": "not found"})
        except (ValueError, KeyError, json.JSONDecodeError) as exc:
            self._json(400, {"error": str(exc)})
        except Exception:
            traceback.print_exc()
            self._json(500, {"error": "internal server error"})

    def do_DELETE(self) -> None:  # noqa: N802
        try:
            if not self.path.startswith("/v1/memories/"):
                self._json(404, {"error": "not found"})
                return
            memory_id = self.path.split("/")[3]
            payload = self._body()
            ok = self.store.delete_memory(memory_id, payload["tenant_id"], payload["user_id"])
            self._json(200 if ok else 404, {"deleted": ok})
        except (ValueError, KeyError, json.JSONDecodeError) as exc:
            self._json(400, {"error": str(exc)})


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8787)
    parser.add_argument("--db", default=str(Path("data") / "rag.sqlite"))
    args = parser.parse_args()
    store = RagStore(args.db)
    seed_if_empty(store)
    warmup_started = time.perf_counter()
    warmup = store.warmup_knowledge_embeddings()
    warmup["latency_ms"] = round((time.perf_counter() - warmup_started) * 1000, 2)
    print(f"RAG retrieval ready: {json.dumps(warmup, ensure_ascii=False)}")
    RagHandler.store = store
    RagHandler.orchestrator = DialogueOrchestrator(store)
    server = ThreadingHTTPServer((args.host, args.port), RagHandler)
    print(f"RAG service listening on http://{args.host}:{args.port} (database: {os.path.abspath(args.db)})")
    server.serve_forever()


if __name__ == "__main__":
    main()
