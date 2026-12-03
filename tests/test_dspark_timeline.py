"""Round/token/SSE join with synthetic clocks, including cross-round coalescing."""

import json
import subprocess
import sys
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path

from uni3sim_pro.ds41_model import MODEL, REVISION


def write(path, value):
    path.write_text(json.dumps(value))


def rows(path, value):
    path.write_text("".join(json.dumps(row) + "\n" for row in value))


def seed(root):
    sid = "session-abc"
    write(
        root / "session.json",
        {
            "session_id": sid,
            "mode": "observed",
            "world_size": 8,
            "model": MODEL,
            "dspark_k": 3,
            "completed": True,
            "scheduler_observed": True,
            "hardware_run_performed": False,
            "target": "h100-sxm-80gb",
            "source_kind": "synthetic_fixture",
        },
    )
    write(
        root / "server.json",
        {"source_kind": "synthetic_fixture", "engram_placement": "host", "dspark_k": 3},
    )
    ids = [9, 9, 9, 8]
    chunks = [[220, [9, 9]], [240, [9]], [260, [8]]]
    write(
        root / "client.json",
        {
            "session_id": sid,
            "world_size": 8,
            "clock_domain": "boot",
            "engine_ids": {"r": "wire"},
            "workload": {
                "model": MODEL,
                "revision": REVISION,
                "modality": "text",
                "speculative_tokens": 3,
                "session_id": sid,
                "requests": [{"id": "r", "prompt_ids": [1, 2], "output_ids": ids}],
            },
            "token_chunks": {
                "requests": [
                    {
                        "id": "wire",
                        "chunks": chunks,
                        "output_tokens": 4,
                        "issue_ns": 12,
                        "complete_ns": 300,
                    }
                ]
            },
            "client_trace": {
                "requests": [
                    {
                        "id": "r",
                        "issue_ns": 12,
                        "complete_ns": 300,
                        "chunks": [[t, len(i)] for t, i in chunks],
                        "infx_first_choice_ns": 210,
                        "infx_last_choice_ns": 270,
                    }
                ]
            },
        },
    )
    m1 = {
        "id": "wire-0",
        "before": 0,
        "scheduled": 2,
        "kv_after": 2,
        "proposed_ids": [],
        "raw_sampled_ids": [9],
        "committed_ids": [9],
    }
    m2 = {
        "id": "wire-0",
        "before": 2,
        "scheduled": 4,
        "kv_after": 5,
        "proposed_ids": [9, 9, 77],
        "raw_sampled_ids": [9, 9, 8],
        "committed_ids": [9, 9, 8],
    }
    sched = []
    ranks = [[] for _ in range(8)]
    for batch, member, t in ((1, m1, 20), (2, m2, 110)):
        identity = {
            "session_id": sid,
            "world_size": 8,
            "clock_domain": "boot",
            "batch": batch,
        }
        sched.append(
            dict(
                **identity,
                source_kind="synthetic_scheduler",
                schedule_ns=t,
                update_begin_ns=t + 60,
                update_end_ns=t + 70,
                members=[member],
            )
        )
        for rank in range(8):
            ranks[rank].append(
                dict(
                    **identity,
                    rank=rank,
                    device_uuid=f"fixture-{rank}",
                    source_kind="synthetic_worker",
                    members=[{k: member[k] for k in ("id", "before", "scheduled")}],
                    target_ns=8 + rank,
                    verify_ns=10 - rank,
                    draft_ns=2,
                    phase_host_bounds={
                        "target": [t + 1, t + 5],
                        "verify": [t + 8, t + 9],
                        "draft": [t + 10, t + 11],
                    },
                )
            )
    rows(root / "phases-scheduler.jsonl", sched)
    for rank, rr in enumerate(ranks):
        rows(root / f"phases-rank-{rank}.jsonl", rr)
    meta = {
        "kind": "meta",
        "model": MODEL,
        "revision": REVISION,
        "session_id": sid,
        "world_size": 8,
        "dspark_k": 3,
    }
    rows(
        root / "scheduler.drafts.jsonl",
        [
            meta,
            {
                "kind": "draft",
                "after_batch": 1,
                "id": "wire-0",
                "drafted_ids": [9, 9, 77],
                "disposition": "next_verify",
            },
            {
                "kind": "draft",
                "after_batch": 2,
                "id": "wire-0",
                "drafted_ids": [44],
                "disposition": "terminal",
            },
        ],
    )
    return sched, ranks


class TimeJoinTests(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(
            find_spec("uni3sim_pro.dspark_timeline"), "missing DSpark round-to-SSE join"
        )
        from uni3sim_pro.dspark_timeline import build_timeline

        self.run_timeline = build_timeline
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.s, self.r = seed(self.root)

    def test_split_coalesced_repeated_ids_and_per_rank_path(self):
        t = self.run_timeline(self.root)
        first, second = t["requests"]["r"]
        self.assertEqual(
            [
                (p["index"], p["output_start"], p["output_end"])
                for p in first["packets"]
            ],
            [(0, 0, 1)],
        )
        self.assertEqual(
            [
                (p["index"], p["output_start"], p["output_end"])
                for p in second["packets"]
            ],
            [(0, 1, 2), (1, 2, 3), (2, 3, 4)],
        )
        self.assertEqual(
            (second["first_packet_ns"], second["last_packet_ns"]), (220, 260)
        )
        self.assertEqual(t["batches"][0]["critical_gpu_ns"], 20)
        self.assertEqual(t["batches"][0]["target_ns"], 15)
        self.assertEqual(t["batches"][1]["members"][0]["rolled_back_positions"], 1)
        self.assertEqual(t["batches"][0]["members"][0]["id"], "r")
        self.assertFalse(t["hardware_run_performed"])

    def test_missing_rank_and_missing_batch_rejected(self):
        f = self.root / "phases-rank-7.jsonl"
        f.unlink()
        with self.assertRaisesRegex(ValueError, "rank"):
            self.run_timeline(self.root)
        rows(f, self.r[7][:1])
        with self.assertRaisesRegex(ValueError, "batch"):
            self.run_timeline(self.root)

    def test_public_cli_exports_once(self):
        dst = self.root / "timeline.json"
        cmd = [
            sys.executable,
            "-m",
            "uni3sim_pro.dspark_timeline",
            "--session",
            str(self.root),
            "--out",
            str(dst),
        ]
        first = subprocess.run(cmd, capture_output=True, text=True, check=False)
        self.assertEqual(first.returncode, 0, first.stderr)
        self.assertTrue(dst.is_file())
        self.assertEqual(json.loads(dst.read_text()), self.run_timeline(self.root))
        second = subprocess.run(cmd, capture_output=True, text=True, check=False)
        self.assertNotEqual(second.returncode, 0)

    def test_link_generated_drafts_to_later_verification_and_keep_unused_tail(self):
        t = self.run_timeline(self.root)
        first, second = t["requests"]["r"]
        self.assertIsNone(first["proposal_producer_batch"])
        self.assertEqual(second["proposal_producer_batch"], 1)
        self.assertEqual(first["drafted_after_ids"], [9, 9, 77])
        self.assertEqual(second["drafted_after_ids"], [44])
        f = self.root / "scheduler.drafts.jsonl"
        raw = [json.loads(line) for line in f.read_text().splitlines()]
        raw[1]["drafted_ids"][0] = 700
        rows(f, raw)
        with self.assertRaisesRegex(ValueError, "draft"):
            self.run_timeline(self.root)

    def test_device_completion_is_an_observation_bound_and_rejects_impossible_time(
        self,
    ):
        self.r[1][0]["device_complete_observed_ns"] = 10
        rows(self.root / "phases-rank-1.jsonl", self.r[1])
        with self.assertRaisesRegex(ValueError, "completion"):
            self.run_timeline(self.root)
        self.r[1][0]["device_complete_observed_ns"] = 1024
        rows(self.root / "phases-rank-1.jsonl", self.r[1])
        self.assertEqual(
            self.run_timeline(self.root)["batches"][0]["rank_times"][1][
                "device_complete_observed_ns"
            ],
            1024,
        )

    def test_clock_rank_schema_and_source_mismatches_rejected(self):
        for key, value in (
            ("clock_domain", "remote"),
            ("rank", 4),
            ("session_id", "other"),
            ("source_kind", "cuda_events"),
            ("device_uuid", "fixture-1"),
        ):
            with self.subTest(key=key):
                rr = [dict(row, **{key: value}) for row in self.r[2]]
                rows(self.root / "phases-rank-2.jsonl", rr)
                with self.assertRaises(ValueError):
                    self.run_timeline(self.root)
        rows(self.root / "phases-rank-2.jsonl", self.r[2])
        self.s[1]["members"][0]["kv_after"] = 6
        rows(self.root / "phases-scheduler.jsonl", self.s)
        with self.assertRaisesRegex(ValueError, "rollback|KV"):
            self.run_timeline(self.root)

    def test_rejects_invalid_token_order_and_packet_earlier_than_commit(self):
        f = self.root / "client.json"
        base = f.read_text()
        for chunks in (
            [[220, [8, 9]], [240, [9]], [260, [9]]],
            [[118, [9, 9]], [240, [9]], [260, [8]]],
        ):
            c = json.loads(base)
            c["token_chunks"]["requests"][0]["chunks"] = chunks
            c["client_trace"]["requests"][0]["chunks"] = [
                [t, len(i)] for t, i in chunks
            ]
            write(f, c)
            with self.assertRaises(ValueError):
                self.run_timeline(self.root)
