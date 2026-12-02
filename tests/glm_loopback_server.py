"""CPU-only GLM transport fixture: local tokenization, token-ID SSE and scheduler batches."""

import argparse
import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock

from uni3sim_pro.glm_model import MODEL, REVISION


def main():
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["serve"])
    p.add_argument("--target")
    for field in ("tp", "port", "budget", "max-len", "max-seqs"):
        p.add_argument("--" + field, type=int, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    a.out.write_text(
        json.dumps({"source_kind": "synthetic_fixture", "pid": os.getpid()})
    )
    journal_path = os.environ.get("UNI3SIM_GLM_JOURNAL")
    lock = Lock()

    def record(row):
        if journal_path:
            with Path(journal_path).open(
                "x" if row["kind"] == "meta" else "a"
            ) as journal:
                journal.write(json.dumps(row) + "\n")

    record({"kind": "meta", "model": MODEL, "revision": REVISION, "world_size": a.tp})

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path != "/v1/models":
                self.send_error(404)
                return
            self.send_response(200)
            self.end_headers()
            self.wfile.write(json.dumps({"data": [{"id": MODEL}]}).encode())

        def do_POST(self):
            payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if self.path == "/tokenize":
                self.send_response(200)
                self.end_headers()
                self.wfile.write(
                    json.dumps(
                        {
                            "tokens": [
                                10 + i for i, _ in enumerate(payload["prompt"].split())
                            ]
                        }
                    ).encode()
                )
                return
            if self.path != "/v1/completions" or os.getenv("GLM_LOOPBACK_FAIL"):
                self.send_error(503)
                return
            name = "cmpl-" + self.headers["X-Request-Id"]
            req_id = name + "-0"
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()

            def frame(row):
                body = row if isinstance(row, str) else json.dumps(row)
                self.wfile.write(("data: " + body + "\n\n").encode())
                self.wfile.flush()

            n = len(payload["prompt"])
            for i in range(payload["max_tokens"]):
                with lock:
                    record(
                        {
                            "kind": "batch",
                            "members": [
                                {
                                    "id": req_id,
                                    "before": 0 if not i else n + i - 1,
                                    "scheduled": n if not i else 1,
                                }
                            ],
                        }
                    )
                frame(
                    {
                        "id": name,
                        "choices": [{"index": 0, "token_ids": [8 + i], "text": "t"}],
                    }
                )
            frame(
                {
                    "id": name,
                    "choices": [],
                    "usage": {
                        "prompt_tokens": n,
                        "completion_tokens": payload["max_tokens"],
                    },
                }
            )
            frame("[DONE]")

    with ThreadingHTTPServer(("127.0.0.1", a.port), Handler) as service:
        service.serve_forever()


if __name__ == "__main__":
    main()
