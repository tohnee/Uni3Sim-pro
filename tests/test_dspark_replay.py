import copy
import unittest
from importlib.util import find_spec


class DSparkReplayTests(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(
            find_spec("uni3sim_pro.dspark_replay"), "missing four-way replay"
        )
        from uni3sim_pro import dspark_replay

        self.m = dspark_replay
        self.data = self.m.smoke_input()

    def test_same_arrivals_and_only_commits_count_in_metrics(self):
        result = self.m.compare(self.data, world=4)
        self.assertFalse(result["hardware_run_performed"])
        expected = {r["id"]: r["output_ids"] for r in self.data["requests"]}
        for arm in ("on", "off"):
            for policy in ("fixed", "free"):
                b = result[arm][policy]
                self.assertEqual(b["output_ids"], expected)
                self.assertEqual(
                    b["scores"]["inferencex"]["output_tokens"],
                    sum(map(len, expected.values())),
                )
                for row, request in zip(
                    b["trace"]["requests"], self.data["requests"], strict=True
                ):
                    self.assertEqual(row["issue_ns"], request["at_ns"])
                    self.assertEqual(
                        sum(chunk[1] for chunk in row["chunks"]),
                        len(expected[row["id"]]),
                    )
                for step in b["steps"]:
                    self.assertEqual(
                        step["cost_ns"], step["target_ns"] + step["draft_ns"]
                    )
                    self.assertLessEqual(
                        sum(x["scheduled"] for x in step["members"]), 16
                    )
            self.assertIsNotNone(result[arm]["first_shape_difference"])
        self.assertGreater(result["on"]["fixed"]["steps"][0]["draft_ns"], 0)
        self.assertTrue(
            any(
                s["target_samples"] > sum(x["generated"] for x in s["members"])
                for s in result["on"]["fixed"]["steps"]
            )
        )
        self.assertGreater(
            sum(len(x["rejected_ids"]) for x in result["on"]["free"]["events"]["a"]), 0
        )
        self.assertEqual(result["on"]["fixed"]["events"]["a"][1]["before"], 7)
        self.assertEqual(
            result["on"]["fixed"]["events"]["a"][1]["kv"],
            result["on"]["free"]["events"]["a"][1]["kv"],
        )
        self.assertNotEqual(
            result["comparisons"]["on_minus_off"]["fixed"]["output_tok_s"], 0
        )

    def test_reject_illegal_fixed_shape_extra_round_and_trace_inconsistency(self):
        for mutate in (
            lambda d: d["schedules"]["on"][0]["members"][0].update(before=2),
            lambda d: d["drafts"]["a"].append(copy.deepcopy(d["drafts"]["a"][0])),
            lambda d: d["requests"][0]["output_ids"].__setitem__(1, 999),
            lambda d: d["drafts"]["a"][0].update(proposed_ids=[9] * 6),
        ):
            data = copy.deepcopy(self.data)
            mutate(data)
            with self.assertRaises(ValueError):
                self.m.compare(data, world=4)

    def test_free_schedules_prearrival_and_full_width_without_acceptance_lookahead(
        self,
    ):
        r = self.m.compare(self.data, world=8, budget=8, cap=4)
        arrivals = {x["id"]: x["at_ns"] for x in self.data["requests"]}
        for step in r["on"]["free"]["steps"]:
            self.assertLessEqual(sum(x["scheduled"] for x in step["members"]), 8)
            for m in step["members"]:
                self.assertGreaterEqual(step["start_ns"], arrivals[m["id"]])
        first = r["on"]["free"]["events"]["a"][1]
        self.assertEqual(len(first["proposed_ids"]), 5)
        self.assertEqual(first["accepted_ids"], [21])

    def test_saturated_engine_does_not_admit_a_third_unfinished_request(self):
        del self.data[
            "drafter_after"
        ]  # independent schedule with different prompt lengths
        for req in self.data["requests"]:
            req.update(at_ns=0, prompt_ids=[10])
        self.data["drafts"]["a"][0]["proposed_ids"] = [21, 90, 91]
        self.data["drafts"]["b"][0]["proposed_ids"] = [80, 81, 82, 83, 84]
        for arm, widths in (
            (
                "on",
                {"a": [(1, 4), (3, 4), (7, 1)], "b": [(1, 6), (2, 4)], "c": [(1, 1)]},
            ),
            (
                "off",
                {
                    r["id"]: [(j, 1) for j in range(1, len(r["output_ids"]))]
                    for r in self.data["requests"]
                },
            ),
        ):
            self.data["schedules"][arm] = [
                {"members": [{"id": rid, "before": p, "scheduled": q}]}
                for rid, turns in widths.items()
                for p, q in [(0, 1), *turns]
            ]
        branches = self.m.compare(self.data, world=4, budget=6, cap=2)
        second = branches["on"]["free"]["steps"][1]["members"]
        self.assertEqual([m["id"] for m in second], ["a"])
        # A and B hold both slots while B waits for a six-row verifier batch.
        # Fixed replay of a physically impossible third admission must fail too.
        s = self.data["schedules"]["on"]
        s[:] = [s[0], s[4], s[7], *s[1:4], *s[5:7], s[8]]
        with self.assertRaisesRegex(ValueError, "admission"):
            self.m.compare(self.data, world=4, budget=6, cap=2)

    def test_observed_drafter_outlives_verification_and_terminal_trace(self):
        # Keys are post-target KV frontiers. At A=9, five produced, three scheduled.
        d = self.data
        d["drafter_after"] = {
            "a": {"7": [21, 90, 91, 92, 93], "9": [23, 24, 25, 35, 36], "14": [10] * 5},
            "b": {"3": [80, 81], "4": [43, 44, 90]},
            "c": {},
        }
        b = self.m.compare(d)["on"]["fixed"]
        terminal = next(
            s
            for s in b["steps"]
            if s["members"][0]["id"] == "a" and s["members"][0]["before"] == 13
        )
        self.assertEqual(terminal["draft_work"]["block_rows"], 5)
        self.assertEqual(terminal["draft_work"]["context_tokens"], 1)
        self.assertEqual(terminal["drafted_after"]["a"], [10] * 5)
        d["drafter_after"]["a"]["9"][1] = 111
        with self.assertRaisesRegex(ValueError, "produced"):
            self.m.compare(d)

    def test_replicated_seed_and_configured_parallel_draft_width(self):
        # ReplicatedLinear main_proj and disable_tp context_wkv execute on every rank.
        w4 = self.m.draft_work(3, [128], 4, 2)
        w8 = self.m.draft_work(3, [128], 8, 2)
        self.assertEqual(w4["block_rows"], 2)
        for key, op in (
            ("flops_by_op", "context_projection"),
            ("bytes_by_op", "context_weights"),
        ):
            self.assertEqual(w8[key][op], 2 * w4[key][op])

    def test_markov_head_runs_each_full_vocab_projection_on_each_rank(self):
        w = self.m.draft_work(1, [7], 8, 5)
        self.assertEqual(w["flops_by_op"]["markov_head"], 2 * 5 * 256 * 129280 * 8)
        self.assertEqual(w["bytes_by_op"]["markov_head"], 8 * 2 * 256 * (129280 + 5))
        # Redundant final proposals must remain in the public demo even with no next verification.
        result = self.m.compare(self.data)
        terminal = [
            s for s in result["on"]["fixed"]["steps"] if s["members"][0]["id"] == "a"
        ][-1]
        self.assertEqual(len(terminal["drafted_after"]["a"]), 5)

    def test_independent_arm_outputs_and_external_tp(self):
        d = self.data
        d["requests"][0]["off_output_ids"] = [73] * len(d["requests"][0]["output_ids"])
        d.update(source_kind="external_schedule", world_size=4)
        with self.assertRaises(ValueError):
            self.m.compare(d, world=8)
        r = self.m.compare(d, world=4)
        self.assertFalse(r["same_committed_outputs"])
        self.assertEqual(
            r["off"]["free"]["output_ids"]["a"], d["requests"][0]["off_output_ids"]
        )


class TargetVerifyTests(unittest.TestCase):
    def test_one_verifier_batch_with_all_lm_head_rows(self):
        from uni3sim_pro.ds41_model import step_work

        args = {
            "requests": {"r": {"prompt_ids": [1, 2], "output_ids": [3, 4, 5, 6, 7]}}
        }
        members = [{"id": "r", "before": 2, "scheduled": 4, "generated": 4}]
        with self.assertRaises(ValueError):
            step_work(members, 4, **args)
        work = step_work(members, 4, **args, verify=True)
        self.assertEqual(work["flops_by_op"]["lm_head"], 4 * 2 * 5120 * 129280)
        self.assertEqual(work["bytes_by_op"]["lm_head_weights"], 5120 * 129280 * 2)
