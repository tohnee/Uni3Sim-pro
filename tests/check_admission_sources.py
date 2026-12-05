"""Check two verified vLLM scheduler entry points. See docs/请求接纳与分歧.md."""

import ast
import hashlib
import os
import unittest
from pathlib import Path
from types import SimpleNamespace

from uni3sim_pro.rank_launch import RankSchedulerMixin

SHA = {
    "ds41": "8f5bd5d0a4ee344d23466fdb842716042673f6c9a081d5c80bae565a9d514b41",
    "qwen4": "68c62516adbaad23cd4eb7e866c84f4f7a8cbe2a642b259d8fb0446f0d7dcd6d",
}


class SourceTest(unittest.TestCase):
    def check(self, family):
        path = Path(os.environ["ADMISSION_SOURCE_DIR"]) / (family + ".py")
        raw = path.read_bytes()
        self.assertEqual(hashlib.sha256(raw).hexdigest(), SHA[family])
        wanted = {"add_request", "_enqueue_waiting_request"}
        sched = next(
            n
            for n in ast.parse(raw).body
            if isinstance(n, ast.ClassDef) and n.name == "Scheduler"
        )
        funcs = [
            n for n in sched.body if isinstance(n, ast.FunctionDef) and n.name in wanted
        ]
        self.assertEqual({n.name for n in funcs}, wanted)
        namespace = {"Request": object}
        exec(  # noqa: S102 - hashes checked before compiling
            compile(ast.Module(body=funcs, type_ignores=[]), str(path), "exec"),
            namespace,
        )
        parent = type("Upstream", (), {name: namespace[name] for name in wanted})
        obs = type("Observed", (RankSchedulerMixin, parent), {})()
        obs.requests = {}
        obs._is_blocked_waiting_status = lambda s: False
        obs._holds_kv_blocks = lambda r: False
        obs.connector = None
        obs.ec_connector = None
        obs.collect_stats = obs.log_stats = False
        obs.spec_decode_metrics_level = "none"
        entries = []
        obs.waiting = SimpleNamespace(add_request=entries.append)
        req = SimpleNamespace(request_id="req", status="waiting", resumable=False)
        obs.add_request(req)
        self.assertEqual(entries, [req])
        self.assertEqual(obs.requests, {"req": req})
        self.assertEqual(len(obs._rank_admissions), 1)
        row = obs._rank_admissions[0]
        self.assertEqual(row["id"], "req")
        self.assertGreaterEqual(row["admitted_ns"], row["enqueue_begin_ns"])

    def test_ds(self):
        self.check("ds41")

    def test_qwen4(self):
        self.check("qwen4")
