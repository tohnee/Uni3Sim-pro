"""CPU-only GLM transport fixture: local tokenization, token-ID SSE and scheduler batches."""

import argparse
import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from itertools import count
from pathlib import Path
from threading import Lock
from time import monotonic_ns

from uni3sim_pro import glm_model


def verification_rounds(prompt_len, output_len, k, *, budget=None):
    """Independent token fixture matching the client stream selected for both arms."""
    start = 0
    if budget and not k:
        while prompt_len - start > budget:
            yield start, budget, [], [], start + budget
            start += budget
    yield start, prompt_len - start, [], [8], prompt_len
    emitted = 1
    while emitted < output_len:
        before = prompt_len + emitted - 1
        remaining = output_len - emitted
        width = min(remaining - 1, k)
        candidates = list(range(8 + emitted, 8 + emitted + width))
        accepted = width
        if width > 1 and emitted == 1:
            accepted = 1
            candidates[accepted] += 100
        raw = list(range(8 + emitted, 9 + emitted + accepted))
        yield before, 1 + width, candidates, raw, before + 1 + accepted
        emitted += len(raw)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["serve"])
    p.add_argument("--target")
    p.add_argument("--family", choices=("glm", "ds41", "qwen4"), default="glm")
    p.add_argument("--disable-custom-all-reduce", action="store_true")
    p.add_argument("--engram-placement", default="host")
    p.add_argument("--dspark-k", type=int, choices=range(6), default=0)
    for field in ("tp", "port", "budget", "max-len", "max-seqs"):
        p.add_argument("--" + field, type=int, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    model = glm_model
    if a.family == "ds41":
        from uni3sim_pro import ds41_model as model
    elif a.family == "qwen4":
        from uni3sim_pro import qwen4_model as model
    capture_enabled = os.getenv("UNI3SIM_RANK_CAPTURE") == "1"
    journal_path = os.environ.get(f"UNI3SIM_{a.family.upper()}_JOURNAL")
    recorder = None
    if capture_enabled or os.getenv("UNI3SIM_TRIO_CPU"):
        from tests.rank_loopback_workers import BaselineFixture, Fixture

        cls = Fixture if journal_path else BaselineFixture
        recorder = cls(
            model,
            a.family,
            a.disable_custom_all_reduce,
            budget=a.budget,
            cap=a.max_seqs,
        )
    a.out.write_text(
        json.dumps(
            {
                "source_kind": "synthetic_fixture",
                "rank_capture": capture_enabled,
                "worker_pids": [p.pid for p in recorder.pool] if recorder else [],
                "pid": os.getpid(),
                "engram_placement": a.engram_placement,
                "prefill_policy": "reference",
                "dspark_k": a.dspark_k,
            }
        )
    )
    lock = Lock()
    sequence = count(1)
    timed = bool(
        journal_path and a.family == "ds41" and os.getenv("UNI3SIM_PHASECAL") == "1"
    )

    def phases(batch, stamp, member, has_draft):
        from uni3sim_pro.phasecal_clock import clock_domain

        sid = os.environ["UNI3SIM_DS41_SESSION_ID"]
        header = {
            "batch": batch,
            "session_id": sid,
            "clock_domain": clock_domain(sid),
            "world_size": a.tp,
        }
        width = member["scheduled"]
        base = 145 if a.target.startswith("h20") else 95

        def emit(name, data):
            path = Path(journal_path).with_name(name)
            with path.open("x" if batch == 1 else "a") as stream:
                stream.write(json.dumps({**header, **data}) + "\n")

        # Synthetic rank intervals fit inside the loopback server's real
        # monotonic envelope. SSE receipts are read by the actual HTTP client.
        for rank in range(a.tp):
            stage_ns = {
                "target": base + width * 8 + rank,
                "verify": base // 4 + width,
                "draft": base + 4 * rank if has_draft else 0,
            }
            cursor = stamp
            bounds = {}
            for stage, dt in stage_ns.items():
                if dt:
                    bounds[stage] = [cursor, cursor + dt]
                    cursor += dt
            emit(
                f"phases-rank-{rank}.jsonl",
                {
                    "source_kind": "synthetic_worker",
                    "rank": rank,
                    "device_uuid": f"fixture-{rank}",
                    "members": [{k: member[k] for k in ("id", "before", "scheduled")}],
                    "phase_host_bounds": bounds,
                    "device_complete_observed_ns": monotonic_ns(),
                    **{p + "_ns": n for p, n in stage_ns.items()},
                },
            )
        begin = monotonic_ns()
        emit(
            "phases-scheduler.jsonl",
            {
                "source_kind": "synthetic_scheduler",
                "members": [member],
                "schedule_ns": stamp,
                "update_begin_ns": begin,
                "update_end_ns": monotonic_ns(),
            },
        )

    def record(row, raw=False):
        if journal_path:
            path = Path(journal_path)
            if raw:
                path = path.with_suffix(".drafts.jsonl")
            with path.open("x" if row["kind"] == "meta" else "a") as journal:
                journal.write(json.dumps(row) + "\n")
            if row["kind"] == "meta" and a.dspark_k and not raw:
                record(row, raw=True)

    record(
        {
            "kind": "meta",
            "model": model.MODEL,
            "revision": model.REVISION,
            "world_size": a.tp,
            "dspark_k": a.dspark_k,
            **(
                {"session_id": os.environ[f"UNI3SIM_{a.family.upper()}_SESSION_ID"]}
                if a.family in ("ds41", "qwen4")
                else {}
            ),
        }
    )

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path != "/v1/models":
                self.send_error(404)
                return
            self.send_response(200)
            self.end_headers()
            self.wfile.write(json.dumps({"data": [{"id": model.MODEL}]}).encode())

        def do_POST(self):
            payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if payload.get("model") != model.MODEL:
                self.send_error(400)
                return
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
            if recorder:
                with lock:
                    recorder.admit(
                        req_id, len(payload["prompt"]), payload["max_tokens"]
                    )
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()

            def frame(row):
                body = row if isinstance(row, str) else json.dumps(row)
                self.wfile.write(("data: " + body + "\n\n").encode())
                self.wfile.flush()

            n = len(payload["prompt"])
            rounds = list(verification_rounds(n, payload["max_tokens"], a.dspark_k, budget=a.budget))
            for index, (before, scheduled, proposed, out_ids, after) in enumerate(
                rounds
            ):
                with lock:
                    stamp = monotonic_ns()
                    batch_number = next(sequence)
                    record(
                        {
                            "kind": "batch",
                            "members": [
                                {
                                    "id": req_id,
                                    "before": before,
                                    "scheduled": scheduled,
                                    **(
                                        {
                                            "proposed_ids": proposed,
                                            "raw_sampled_ids": out_ids,
                                            "committed_ids": out_ids,
                                            "kv_after": after,
                                        }
                                        if a.dspark_k
                                        else {}
                                    ),
                                }
                            ],
                        }
                    )
                    if a.dspark_k:
                        live = index + 1 < len(rounds)
                        next_ids = rounds[index + 1][2] if live else [110] * a.dspark_k
                        record(
                            {
                                "kind": "draft",
                                "after_batch": batch_number,
                                "id": req_id,
                                "drafted_ids": next_ids,
                                "disposition": "next_verify" if live else "terminal",
                                "eligible_for_next_verify": live,
                            },
                            raw=True,
                        )
                    if recorder:
                        recorder.step(req_id,before,scheduled)
                    if timed:
                        phases(
                            batch_number,
                            stamp,
                            {
                                "id": req_id,
                                "before": before,
                                "scheduled": scheduled,
                                "kv_after": after,
                                "raw_sampled_ids": out_ids,
                                "committed_ids": out_ids,
                                "proposed_ids": proposed,
                            },
                            bool(a.dspark_k),
                        )
                if not out_ids:
                    continue
                frame(
                    {
                        "id": name,
                        "choices": [{"index": 0, "token_ids": out_ids, "text": "t"}],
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
