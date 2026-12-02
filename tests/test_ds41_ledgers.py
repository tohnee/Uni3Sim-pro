import json
import subprocess
import sys
import tempfile
import unittest
from copy import deepcopy
from importlib.util import find_spec
from pathlib import Path

from uni3sim_pro.ds41_cli import simulate
from uni3sim_pro.ds41_model import MODEL, REVISION, ngram_rows
from uni3sim_pro.glm_routes import request_hashes
from uni3sim_pro.text_replay import digest


def schedule(n=2):
    return {
        "schema": 1,
        "model": MODEL,
        "revision": REVISION,
        "modality": "text",
        "speculative_tokens": 0,
        "source_kind": "external_schedule",
        "world_size": 4,
        "requests": [
            {
                "id": "r",
                "at_ns": 13,
                "prompt_ids": list(range(n)),
                "output_ids": [91, 92],
            }
        ],
        "steps": [
            {"members": [{"id": "r", "before": 0, "scheduled": n}]},
            {"members": [{"id": "r", "before": n, "scheduled": 1}]},
        ],
    }


def journal(trace, target, policy="reference"):
    r = trace["requests"][0]
    ids = r["prompt_ids"] + r["output_ids"][:-1]
    meta = {
        "kind": "meta",
        "schema": 1,
        "session_id": "capture-1",
        "source_kind": (
            "external_router_export" if target == "routes" else "external_engram_export"
        ),
        "model": MODEL,
        "revision": REVISION,
        "world_size": 4,
        "modality": "text",
        "speculative_tokens": 0,
        "prefill_policy": policy,
        "request_hashes": request_hashes([r]),
        "schedule_sha256": digest(trace["steps"]),
        "workload_sha256": digest(trace["requests"]),
    }
    if target == "engram":
        meta["address_space"] = "layer_global"
    rows = [meta]
    for pos in range(len(ids)):
        layers = (
            (
                range(20)
                if policy == "ced_bounded" and pos < len(r["prompt_ids"]) - 128
                else range(40)
            )
            if target == "routes"
            else (1, 14)
        )
        for layer in layers:
            data = (
                {"expert_ids": [0, 1, 2, 3, 4, 5]}
                if target == "routes"
                else {"row_ids": ngram_rows(ids, pos, layer)}
            )
            rows.append(dict(request_id="r", position=pos, layer=layer, **data))
    return rows


class JournalTests(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(
            find_spec("uni3sim_pro.ds41_ledgers"), "missing DS41 journal importer"
        )
        from uni3sim_pro.ds41_ledgers import import_journal

        self.join = import_journal

    def test_optional_exports_match_hash_addresses_and_feed_both_replays(self):
        t = schedule()
        rs, es = journal(t, "routes"), journal(t, "engram")
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            trace = d / "trace.json"
            trace.write_text(json.dumps(t))
            paths = []
            for field, rows in [("routes", rs), ("engram", es)]:
                p = d / (field + ".jsonl")
                p.write_text(
                    "\n".join(json.dumps(k) for k in [rows[0], *reversed(rows[1:])])
                )
                paths.extend(["--" + field, str(p)])
            out = d / "joined.json"
            cp = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "uni3sim_pro.ds41_ledgers",
                    "--trace",
                    str(trace),
                    *paths,
                    "--out",
                    str(out),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(cp.returncode, 0, cp.stderr)
            joined = json.loads(out.read_text())
        self.assertEqual(joined["ledger_provenance"]["routes"]["record_count"], 120)
        self.assertEqual(joined["ledger_provenance"]["engram"]["record_count"], 6)
        self.assertEqual(
            len(joined["ledger_provenance"]["engram"]["journal_sha256"]), 64
        )
        expected = simulate(self.join(t, "routes", rs), 4, engram_cache_rows=64)
        actual = simulate(joined, 4, engram_cache_rows=64)
        for b in ("fixed", "free"):
            self.assertEqual(actual[b]["trace"], expected[b]["trace"])
            self.assertEqual(
                actual[b]["steps"][1]["work"]["engram"]["host_bytes_by_rank"],
                expected[b]["steps"][1]["work"]["engram"]["host_bytes_by_rank"],
            )
        self.assertEqual(actual["engram_source"], "provided_row_ids")
        self.assertEqual(actual["ledger_provenance"], joined["ledger_provenance"])

    def test_reject_foreign_sessions_metadata_coverage_and_invalid_rows(self):
        t = schedule()
        routes = journal(t, "routes")
        for field, value in [
            ("world_size", 8),
            ("world_size", True),
            ("model", "DSpark"),
            ("revision", "main"),
            ("schedule_sha256", "other"),
            ("workload_sha256", "other"),
            ("request_hashes", {}),
            ("speculative_tokens", 1),
            ("modality", "image"),
            ("source_kind", "synthetic_fixture"),
        ]:
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.join(t, "routes", [dict(routes[0], **{field: value}), *routes[1:]])
        for rows in [
            routes[:-1],
            [*routes, routes[1]],
            [routes[0], dict(routes[1], layer=40), *routes[2:]],
            [routes[0], dict(routes[1], expert_ids=[1, 1, 2, 3, 4, 5]), *routes[2:]],
        ]:
            with self.assertRaises(ValueError):
                self.join(t, "routes", rows)
        eng = journal(t, "engram")
        for rows in [
            eng[:-1],
            [eng[0], dict(eng[1], layer=2), *eng[2:]],
            [eng[0], dict(eng[1], row_ids=[0] * 24), *eng[2:]],
            [dict(eng[0], address_space="physical"), *eng[1:]],
        ]:
            with self.assertRaises(ValueError):
                self.join(t, "engram", rows)
        only = self.join(t, "routes", routes)
        with self.assertRaises(ValueError):
            self.join(only, "routes", routes)
        with self.assertRaises(ValueError):
            self.join(only, "engram", [dict(eng[0], session_id="another"), *eng[1:]])

    def test_bounded_prefill_coverage_depends_on_absolute_prompt_suffix(self):
        t = schedule(130)
        rows = journal(t, "routes", "ced_bounded")
        joined = self.join(t, "routes", rows)
        self.assertEqual(len(joined["routes"]["r"]["0"]), 20)
        self.assertEqual(len(joined["routes"]["r"]["2"]), 40)
        self.assertEqual(len(joined["routes"]["r"]["130"]), 40)
        with self.assertRaises(ValueError):
            self.join(t, "routes", [*rows, dict(rows[1], layer=39)])
        with self.assertRaises(ValueError):
            self.join(
                t, "routes", [dict(rows[0], prefill_policy="reference"), *rows[1:]]
            )

    def test_bucket_local_ids_roundtrip_and_raw_rows_unmodified(self):
        t = schedule()
        eng = journal(t, "engram")
        eng[0]["address_space"] = "bucket_local"
        for row in eng[1:]:
            row["row_ids"] = [i for i in range(24)]
        original = deepcopy(eng)
        joined = self.join(t, "engram", eng)
        self.assertEqual(eng, original)
        self.assertEqual(joined["engram"]["r"]["2"]["14"], list(range(24)))
        self.assertNotIn("engram", t)

    def test_replay_revalidates_imported_observation_and_arrival_digests(self):
        t = schedule()
        joined = self.join(t, "engram", journal(t, "engram"))
        with self.assertRaisesRegex(ValueError, "world size"):
            simulate(joined, 8, fixed=False)
        for path in ("engram", "arrivals", "fixed"):
            stale = deepcopy(joined)
            if path == "engram":
                stale["engram"]["r"]["0"]["1"][0] += 1
            elif path == "arrivals":
                stale["requests"][0]["at_ns"] += 1
            else:
                stale["steps"][0]["members"][0]["generated"] = 1
            with (
                self.subTest(path=path),
                self.assertRaisesRegex(ValueError, "provenance"),
            ):
                simulate(stale, 4)
