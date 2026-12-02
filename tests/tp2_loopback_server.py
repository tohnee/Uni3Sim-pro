"""Loopback SSE fixture with a scheduler and two spawned CPU workers on independent fake CUDA clocks."""

import json
import os
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from multiprocessing import get_context
from pathlib import Path
from threading import Lock
from time import monotonic_ns
from types import SimpleNamespace as NS

from tests.test_tp2_hooks import Tensor
from tests.test_vllm_hooks import Event
from tests.tp2_fixture import journals
from uni3sim_pro.calibration_cli import boot_clock
from uni3sim_pro.tp2_hooks import RankTimer, SchedulerJournal


def writer(path, meta):
    fp = path.open("x", buffering=1)
    identity = dict(run_id=os.environ["UNI3SIM_CAPTURE_ID"], clock_id=boot_clock())

    def emit(row):
        if row["kind"] in ("meta", "sealed"):
            row = dict(row, **identity)
        fp.write(json.dumps(row) + "\n")

    emit(dict(meta, pid=os.getpid()))
    return emit


def worker(rank, path, head, pipe):
    emit = writer(path, head)
    stream = NS(now=(rank + 1) * 3000000000)

    def work(ns, x):
        stream.now += ns + rank * 100
        return x

    dist = NS(
        all_gather_into_tensor=lambda y, x, group: work(2500, None),
        gather=lambda *a: None,
        all_reduce=lambda *a: None,
    )
    py = NS(all_reduce=lambda x: work(1500, x))
    comm = NS(device_group=object(), ca_comm=None, qr_comm=None, symm_mem_comm=None, pynccl_comm=py)
    comm.all_reduce = lambda x: py.all_reduce(x)

    def gather(x):
        result = Tensor((1, 151936))
        dist.all_gather_into_tensor(result, x, group=comm.device_group)
        return work(500, result)

    comm.all_gather = gather
    comm.gather = lambda x: None
    timer = RankTimer(NS(Event=Event, current_stream=lambda: stream), emit)
    timer.install(comm, dist)
    while True:
        output = pipe.recv()

        def run(o):
            comm.all_reduce(Tensor((sum(o.num_scheduled_tokens.values()), 2560)))
            comm.all_gather(Tensor((1, 75968)))

        timer.run(output, run)
        pipe.send(True)


def main():
    run = os.environ["UNI3SIM_CAPTURE_ID"]
    path = Path(os.environ["UNI3SIM_CAPTURE_JOURNAL"]).parent
    _, sc, ranks = journals(os.environ["UNI3SIM_TP2_ARM"], "http", os.environ["UNI3SIM_TP2_TARGET"])
    scheduler = SchedulerJournal(run, writer(path / "scheduler.jsonl", sc[0]))
    ctx = get_context("spawn")
    pipes = []
    for rank in range(2):
        parent, child = ctx.Pipe()
        proc = ctx.Process(
            target=worker, args=(rank, path / f"rank-{rank}.jsonl", ranks[rank][0], child), daemon=True
        )
        proc.start()
        child.close()
        pipes.append(parent)
    lock = Lock()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200 if self.path == "/health" else 404)
            self.end_headers()

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            name = "cmpl-" + self.headers["X-Request-Id"]
            key = name + "-0"
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()

            def frame(obj):
                encoded = obj if isinstance(obj, str) else json.dumps(obj)
                self.wfile.write(("data: " + encoded + "\n\n").encode())
                self.wfile.flush()

            with lock:
                n = len(body["prompt"])
                for i in range(body["max_tokens"]):
                    out = NS(
                        num_scheduled_tokens={key: n if not i else 1},
                        scheduled_new_reqs=[NS(req_id=key, num_computed_tokens=0 if not i else n + i - 1)],
                        scheduled_cached_reqs=NS(req_ids=[], num_computed_tokens=[]),
                    )
                    scheduler.begin(out, monotonic_ns())
                    for pipe in pipes:
                        pipe.send(out)
                    for pipe in pipes:
                        pipe.recv()
                    item = NS(
                        request_id=key,
                        new_token_ids=[80 + i],
                        finish_reason=0 if i + 1 == body["max_tokens"] else None,
                    )
                    scheduler.finish(out, {0: NS(outputs=[item])}, monotonic_ns())
                    frame(dict(id=name, choices=[dict(index=0, token_ids=item.new_token_ids, text="t")]))
            frame(
                dict(id=name, choices=[], usage=dict(prompt_tokens=n, completion_tokens=body["max_tokens"]))
            )
            frame("[DONE]")

    with ThreadingHTTPServer(("127.0.0.1", int(sys.argv[1])), Handler) as server:
        server.serve_forever()


if __name__ == "__main__":
    main()
