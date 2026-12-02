import hashlib
import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path

from uni3sim_pro.glm_cli import smoke_input


class RouteExportTests(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(
            importlib.util.find_spec("uni3sim_pro.glm_routes"),
            "missing independent expert route importer",
        )
        from uni3sim_pro.glm_routes import import_journal

        self.join = import_journal
        self.trace = dict(smoke_input(), source_kind="external_schedule", world_size=4)

        def digest(ids):
            return hashlib.sha256(
                json.dumps(ids, separators=(",", ":")).encode()
            ).hexdigest()

        self.header = {
            "kind": "meta",
            "schema": 1,
            "model": self.trace["model"],
            "revision": self.trace["revision"],
            "world_size": 4,
            "source_kind": "external_router_export",
            "session_id": "router-session-17",
            "request_hashes": {
                r["id"]: {
                    "prompt_sha256": digest(r["prompt_ids"]),
                    "output_sha256": digest(r["output_ids"]),
                }
                for r in self.trace["requests"]
            },
        }
        self.rows = [
            {
                "request_id": r["id"],
                "position": i,
                "layer": l,
                "expert_ids": list(range(8)),
            }
            for r in self.trace["requests"]
            for i in range(len(r["prompt_ids"]) + len(r["output_ids"]) - 1)
            for l in range(3, 45)
        ]

    def test_jsonl_to_replay_both_schedules_with_exact_ledger(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            trace, journal, out, report = (
                base / name
                for name in ("trace.json", "routes.jsonl", "joined.json", "report.json")
            )
            trace.write_text(json.dumps(self.trace))
            journal.write_text(
                "\n".join(json.dumps(r) for r in [self.header, *reversed(self.rows)])
            )
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "uni3sim_pro.glm_routes",
                    "--trace",
                    str(trace),
                    "--journal",
                    str(journal),
                    "--out",
                    str(out),
                ],
                check=True,
            )
            new = json.loads(out.read_text())
            self.assertEqual(new["routes"]["short"]["0"]["3"], list(range(8)))
            self.assertEqual(
                new["routing_provenance"]["session_id"], "router-session-17"
            )
            self.assertEqual(
                new["routing_provenance"]["journal_sha256"],
                hashlib.sha256(journal.read_bytes()).hexdigest(),
            )
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "uni3sim_pro",
                    "glm",
                    "replay",
                    "--trace",
                    str(out),
                    "--out",
                    str(report),
                ],
                check=True,
            )
            replay = json.loads(report.read_text())
            self.assertEqual(replay["routing_source"], "provided_expert_ids")
            self.assertTrue(replay["fixed"] and replay["free"])

    def test_all_rows_required_without_duplicates_or_impossible_indices(self):
        for rows in [
            self.rows[:-1],
            self.rows + [self.rows[0]],
            [dict(self.rows[0], position=-1), *self.rows[1:]],
            [dict(self.rows[0], layer=2), *self.rows[1:]],
            [dict(self.rows[0], expert_ids=[0] * 8), *self.rows[1:]],
            [dict(self.rows[0], expert_ids=list(range(281, 289))), *self.rows[1:]],
        ]:
            with self.subTest(example=rows[0]), self.assertRaises(ValueError):
                self.join(self.trace, iter([self.header, *rows]))

    def test_identity_and_both_token_digests_must_match(self):
        for header in [
            dict(self.header, revision="wrong"),
            dict(self.header, world_size=8),
            dict(self.header, session_id=""),
        ]:
            with self.assertRaises(ValueError):
                self.join(self.trace, iter([header, *self.rows]))
        for side in ("prompt_sha256", "output_sha256"):
            bad = deepcopy(self.header)
            bad["request_hashes"]["long"][side] = "0" * 64
            with self.assertRaises(ValueError):
                self.join(self.trace, iter([bad, *self.rows]))
        with self.assertRaises(ValueError):
            self.join(
                dict(self.trace, source_kind="synthetic_fixture"),
                iter([self.header, *self.rows]),
            )
