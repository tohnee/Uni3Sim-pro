"""CPU transport fixture for a managed-process smoke test. No model or GPU is used."""

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from itertools import count
import json
import os
from pathlib import Path
import sys
from threading import Lock
from time import monotonic_ns, sleep

from uni3sim_pro.calibration_cli import boot_clock
from tests.test_calibration import sample


def main():
    run = os.environ["UNI3SIM_CAPTURE_ID"]
    stream = Path(os.environ["UNI3SIM_CAPTURE_JOURNAL"]).open("x", buffering=1)

    def event(kind, **fields):
        stream.write(json.dumps(dict(kind=kind, **fields)) + "\n")

    event("meta", run_id=run, profile=sample()["profile"], clock_id=boot_clock())
    lock = Lock()
    seq = count()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200 if self.path == "/health" else 404)
            self.end_headers()

        def do_POST(self):
            data = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            name = "cmpl-" + self.headers["X-Request-Id"]
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()

            def frame(x):
                msg = json.dumps(x) if isinstance(x, dict) else x
                self.wfile.write(("data: " + msg + "\n\n").encode())
                self.wfile.flush()

            with lock:
                prompt = len(data["prompt"])
                for i in range(data["max_tokens"]):
                    start = monotonic_ns()
                    sleep(0.0003)
                    end = monotonic_ns()
                    member = dict(
                        id=name + "-0",
                        before=0 if i == 0 else prompt + i - 1,
                        scheduled=prompt if i == 0 else 1,
                        ids=[80 + i],
                    )
                    event(
                        "step",
                        step=dict(
                            id=next(seq),
                            start_ns=start,
                            release_ns=end,
                            runner_start_ns=start,
                            runner_end_ns=end,
                            gpu_start_ns=start,
                            gpu_end_ns=end,
                            gpu_ns=end - start,
                            members=[member],
                        ),
                    )
                    frame(dict(id=name, choices=[dict(index=0, text="t", token_ids=member["ids"])]))
                if name == "cmpl-uni3seal-" + run:
                    event("sealed", run_id=run)
            frame(
                dict(
                    id=name,
                    choices=[],
                    usage=dict(prompt_tokens=prompt, completion_tokens=data["max_tokens"]),
                )
            )
            frame("[DONE]")

    with ThreadingHTTPServer(("127.0.0.1", int(sys.argv[1])), Handler) as server:
        server.serve_forever()


if __name__ == "__main__":
    main()
