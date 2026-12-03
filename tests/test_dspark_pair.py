"""Contract from a vLLM scheduler outcome to the paired simulator input."""

import copy
import unittest

from uni3sim_pro.ds41_model import MODEL, REVISION


def client():
    r = {
        "id": "req",
        "at_ns": 105,
        "scheduled_at_ns": 100,
        "prompt_ids": [1, 2],
        "output_ids": [11, 12, 14, 15, 16],
    }
    return {
        "workload": {
            "model": MODEL,
            "revision": REVISION,
            "modality": "text",
            "speculative_tokens": 3,
            "session_id": "on",
            "requests": [r],
        },
        "world_size": 4,
        "session_id": "on",
        "engine_ids": {"req": "cmpl-on"},
    }


def journal():
    def step(before, width, draft, raw, final, after):
        return {
            "kind": "batch",
            "members": [
                {
                    "id": "cmpl-on-0",
                    "before": before,
                    "scheduled": width,
                    "proposed_ids": draft,
                    "raw_sampled_ids": raw,
                    "committed_ids": final,
                    "kv_after": after,
                }
            ],
        }

    return [
        {
            "kind": "meta",
            "world_size": 4,
            "model": MODEL,
            "revision": REVISION,
            "session_id": "on",
            "dspark_k": 3,
        },
        step(0, 1, [], [], [], 1),
        step(1, 1, [], [11], [11], 2),
        step(2, 4, [12, 13, 20], [12, 14], [12, 14], 4),
        step(4, 2, [15], [15, 16], [15, 16], 6),
    ]


class DSPairTests(unittest.TestCase):
    def setUp(self):
        from importlib.util import find_spec

        self.assertIsNotNone(
            find_spec("uni3sim_pro.dspark_pair"),
            "missing DSpark capture join and paired cohort",
        )
        from uni3sim_pro import dspark_pair

        self.p = dspark_pair

    def test_native_verifier_before_stop_and_native_kv_watermark(self):
        result = self.p.join_on(client(), journal(), 3)
        self.assertEqual(
            result["drafts"]["req"],
            [
                {"proposed_ids": [12, 13, 20], "accepted_count": 1, "sampled_id": 14},
                {"proposed_ids": [15], "accepted_count": 1, "sampled_id": 16},
            ],
        )
        self.assertEqual(
            result["steps"][2]["members"], [{"id": "req", "before": 2, "scheduled": 4}]
        )
        audit = result["request_events"]["req"]
        self.assertEqual(audit[2]["kv_after"], 4)
        self.assertEqual(audit[2]["first_rejected_id"], 13)
        self.assertEqual(audit[2]["committed_ids"], [12, 14])
        self.assertEqual(result["requests"][0]["output_ids"], [11, 12, 14, 15, 16])

    def test_rejects_tampered_kv_sample_ids_and_mixed_requests(self):
        for field, value in (
            ("kv_after", 5),
            ("raw_sampled_ids", [77, 14]),
            ("committed_ids", [12]),
        ):
            with self.subTest(field=field):
                rows = journal()
                rows[3]["members"][0][field] = value
                with self.assertRaises(ValueError):
                    self.p.join_on(client(), rows, 3)
        rows = journal()
        rows[3]["members"].append(dict(rows[3]["members"][0], id="cmpl-unrelated-0"))
        with self.assertRaises(ValueError):
            self.p.join_on(client(), rows, 3)
        rows = journal()
        rows[0]["session_id"] = "different"
        with self.assertRaises(ValueError):
            self.p.join_on(client(), rows, 3)

    def test_mid_round_limit_keeps_native_and_emitted_views(self):
        cap = client()
        cap["workload"]["requests"][0]["output_ids"] = [11, 12]
        rows = journal()[:4]
        member = rows[-1]["members"][0]
        member.update(raw_sampled_ids=[12, 13, 20, 21], committed_ids=[12], kv_after=3)
        joined = self.p.join_on(cap, rows, 3)
        self.assertEqual(joined["drafts"]["req"][0]["accepted_count"], 3)
        self.assertEqual(joined["request_events"]["req"][-1]["committed_ids"], [12])

    def test_raw_drafter_includes_unscheduled_tail_and_post_completion_work(self):
        rows = journal()
        batches = [
            {**rows[0]},
            *[
                {
                    "kind": "draft",
                    "after_batch": i,
                    "id": "cmpl-on-0",
                    "drafted_ids": ids,
                }
                for i, ids in ((2, [12, 13, 20]), (3, [15, 42]), (4, [110, 111, 112]))
            ],
        ]
        joined = self.p.join_on(client(), rows, 3, raw_drafts=batches)
        self.assertEqual(
            joined["drafter_after"]["req"],
            {"2": [12, 13, 20], "4": [15, 42], "6": [110, 111, 112]},
        )
        partial = {
            "kind": "draft",
            "after_batch": 1,
            "id": "cmpl-on-0",
            "drafted_ids": [-1, -1, -1],
            "disposition": "partial_prefill",
            "eligible_for_next_verify": False,
        }
        terminal = dict(
            batches[-1], disposition="terminal", eligible_for_next_verify=False
        )
        marked = self.p.join_on(
            client(),
            rows,
            3,
            raw_drafts=[batches[0], partial, *batches[1:-1], terminal],
        )
        self.assertNotIn("1", marked["drafter_after"]["req"])
        self.assertEqual(marked["drafter_after"]["req"]["6"], [110, 111, 112])
        with self.assertRaisesRegex(ValueError, "draft"):
            self.p.join_on(client(), rows, 3, raw_drafts=[batches[0], *batches[2:]])
        with self.assertRaisesRegex(ValueError, "draft"):
            self.p.join_on(client(), rows, 3, raw_drafts=[*batches, batches[-1]])

    def test_pair_uses_identical_planned_arrivals_and_keeps_both_output_streams(self):
        on = self.p.join_on(client(), journal(), 3)
        off = {
            **on,
            "session_id": "off",
            "speculative_tokens": 0,
            "requests": copy.deepcopy(on["requests"]),
        }
        off["requests"][0].update(at_ns=110, output_ids=[11, 12, 18, 15, 16])
        paired = self.p.pair_traces(off, on)
        r = paired["requests"][0]
        self.assertEqual(
            (r["at_ns"], r["output_ids"], r["off_output_ids"]),
            (100, [11, 12, 14, 15, 16], [11, 12, 18, 15, 16]),
        )
        self.assertEqual(paired["observed_issue_ns"]["off"]["req"], 110)
        self.assertEqual(paired["observed_issue_ns"]["on"]["req"], 105)
        off["requests"][0]["scheduled_at_ns"] += 1
        with self.assertRaisesRegex(ValueError, "arrival|cohort"):
            self.p.pair_traces(off, on)
