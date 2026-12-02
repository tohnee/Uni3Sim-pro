import json
import subprocess
import sys
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path

MODEL = "deepseek-ai/DeepSeek-V4.1-Flash-1017"
REV = "08c8657f02291e11b6f6b63e0e16014f8e748518"


def cohort():
    return {
        "schema": 1,
        "model": MODEL,
        "revision": REV,
        "modality": "text",
        "speculative_tokens": 0,
        "source_kind": "synthetic_fixture",
        "requests": [
            {"id": "a", "at_ns": 0, "prompt_ids": [10, 11], "output_ids": [30, 31, 32]},
            {"id": "b", "at_ns": 0, "prompt_ids": [20, 21, 22], "output_ids": [40, 41]},
        ],
        "steps": [
            {"members": [{"id": r, "before": p, "scheduled": n}]}
            for r, p, n in [
                ("a", 0, 2),
                ("b", 0, 1),
                ("a", 2, 1),
                ("a", 3, 1),
                ("b", 1, 2),
                ("b", 3, 1),
            ]
        ],
    }


class DeepSeekReplayTests(unittest.TestCase):
    def api(self):
        self.assertIsNotNone(
            find_spec("uni3sim_pro.ds41_cli"), "missing DS41 fixed/free simulator"
        )
        from uni3sim_pro import ds41_cli

        return ds41_cli

    def test_mixed_step_wall_time_is_counted_once(self):
        tally = getattr(self.api(), "phase_accounting", None)
        self.assertTrue(callable(tally), "missing phase accounting")
        work = {"bytes_by_op": {"engram_host": 264}}
        steps = [
            {
                "cost_ns": 17,
                "work": work,
                "members": [
                    {"phase": "prefill", "scheduled": 9},
                    {"phase": "decode", "scheduled": 1},
                ],
            },
            {
                "cost_ns": 11,
                "work": work,
                "members": [{"phase": "decode", "scheduled": 1}],
            },
        ]
        actual = tally(steps)
        self.assertEqual(actual["scheduled_tokens"], {"prefill": 9, "decode": 2})
        self.assertEqual(
            actual["batch_busy_ns"], {"prefill": 0, "decode": 11, "mixed": 17}
        )
        self.assertEqual(actual["host_read_bytes"], 528)

    def test_glm_pricer_and_timeline_entrypoints_still_work(self):
        from uni3sim_pro import glm_cli

        data = glm_cli.smoke_input()
        requests = glm_cli.check_input(data, True)
        for name in ("BatchCosts", "fixed_timeline", "branch", "compare_client"):
            self.assertTrue(callable(getattr(glm_cli, name, None)), name)
        costs = glm_cli.BatchCosts(data, requests, 4, glm_cli.RATES, None)
        batch = glm_cli.fixed_schedule(data["steps"], requests, 16, 4)[0]
        self.assertGreater(costs.price(batch), 0)

    def test_state_budget_includes_hottest_rank_lookup_cache(self):
        merge = getattr(self.api(), "with_engram_cache", None)
        self.assertTrue(callable(merge), "missing rank-local cache accounting")
        state = merge({"total": 512, "raw_window": 64}, [0, 0, 264, 0])
        self.assertEqual(state["total"], 776)
        self.assertEqual(state["attention_total"], 512)
        self.assertEqual(state["engram_cache_bytes_by_rank"], [0, 0, 264, 0])
        self.assertEqual(state["raw_window"], 64)

    def test_same_requests_native_free_and_observed_members_with_chunked_prefill(self):
        d = self.api().simulate(cohort(), 4)
        self.assertEqual(d["free_backend"], "uni3sim.ConformanceBackend")
        self.assertFalse(d["hardware_run_performed"])
        self.assertEqual(d["first_shape_difference"]["index"], 0)
        for b in ("fixed", "free"):
            result = d[b]
            phase = result["phase_accounting"]
            self.assertEqual(phase["scheduled_tokens"], {"prefill": 5, "decode": 3})
            self.assertEqual(
                sum(phase["batch_busy_ns"].values()),
                sum(s["cost_ns"] for s in result["steps"]),
            )
            self.assertEqual(
                phase["host_read_bytes"],
                sum(s["work"]["bytes_by_op"]["engram_host"] for s in result["steps"]),
            )
            self.assertEqual(result["scores"]["inferencex"]["output_tokens"], 5)
            self.assertEqual(result["trace"]["allocated_gpus"], 4)
            self.assertGreater(result["scores"]["inferencex"]["p90_ttft_ns"], 0)
            self.assertGreater(result["scores"]["inferencex"]["p90_tpot_ns"], 0)
            self.assertTrue(
                all(s["cost_ns"] > 0 and s["host_ns"] > 0 for s in result["steps"])
            )
            self.assertGreater(result["peak_state_bytes_per_rank"], 0)
        self.assertEqual(len(d["fixed"]["steps"]), 6)
        self.assertEqual([m["id"] for m in d["fixed"]["steps"][0]["members"]], ["a"])
        self.assertEqual(
            {m["id"] for m in d["free"]["steps"][0]["members"]}, {"a", "b"}
        )
        self.assertEqual(d["routing_source"], "synthetic_deterministic")
        self.assertEqual(d["engram_source"], "checkpoint_token_hash")

    def test_single_node_host_bandwidth_is_not_multiplied_by_tensor_parallel(self):
        mod = self.api()
        for world in (4, 8):
            rates = {**mod.RATES, "host_gbytes_s": 1.0}
            host = mod.simulate(cohort(), world, rates=rates)
            gpu = mod.simulate(cohort(), world, rates=rates, engram_placement="device")
            for a, b in zip(host["fixed"]["steps"], gpu["fixed"]["steps"], strict=True):
                self.assertEqual(a["host_ns"], a["work"]["bytes_by_op"]["engram_host"])
                self.assertEqual(b["host_ns"], 0)
            self.assertEqual(host["workload_sha256"], gpu["workload_sha256"])

    def test_comparison_binds_client_acquisition_session_if_present(self):
        api = self.api()
        d = dict(
            cohort(),
            session_id="capture-A",
            world_size=4,
            source_kind="external_schedule",
        )
        synthetic_client = dict(api.simulate(d, 4)["fixed"]["trace"], endpoint="client")
        client = {"world_size": 4, "workload": d, "client_trace": synthetic_client}
        for fields in ({}, {"session_id": "different-capture"}):
            with (
                self.subTest(fields=fields),
                self.assertRaisesRegex(ValueError, "session"),
            ):
                api.simulate(d, 4, client=dict(client, **fields))
        result = api.simulate(d, 4, client=dict(client, session_id="capture-A"))
        self.assertEqual(result["session_id"], "capture-A")

    def test_single_request_route_and_address_replay_starts_with_cold_cache_on_each_branch(
        self,
    ):
        mod = self.api()
        d = cohort()
        d["requests"] = d["requests"][:1]
        d["steps"] = [s for s in d["steps"] if s["members"][0]["id"] == "a"]
        d["engram"] = {
            "a": {str(t): {str(l): [1] * 24 for l in (1, 14)} for t in range(4)}
        }
        d["routes"] = {
            "a": {str(t): {str(l): list(range(6)) for l in range(40)} for t in range(4)}
        }
        out = mod.simulate(d, 8, engram_cache_rows=256)
        self.assertEqual(out["engram_source"], "provided_row_ids")
        self.assertEqual(out["routing_source"], "provided_expert_ids")
        self.assertTrue(out["engram_sha256"] and out["routes_sha256"])
        self.assertIsNone(out["first_shape_difference"])
        first = out["fixed"]["steps"]
        self.assertEqual(
            [s["host_ns"] for s in first], [s["host_ns"] for s in out["free"]["steps"]]
        )
        self.assertGreater(first[0]["host_ns"], 0)
        self.assertEqual(first[-1]["host_ns"], 0)
        state = first[0]["live_state_bytes_per_rank"]
        self.assertGreater(max(state["engram_cache_bytes_by_rank"]), 0)
        self.assertEqual(
            state["total"],
            state["attention_total"] + max(state["engram_cache_bytes_by_rank"]),
        )
        with self.assertRaisesRegex(ValueError, "state budget"):
            mod.simulate(
                d, 8, engram_cache_rows=256, state_limit_bytes=state["attention_total"]
            )
        self.assertEqual(
            out["fixed"]["trace"]["window_end_ns"],
            out["free"]["trace"]["window_end_ns"],
        )

    def test_reject_mismatched_world_speculation_invalid_resources_and_predict_only_workloads(
        self,
    ):
        mod = self.api()
        d = cohort()
        for changes in (
            {"world_size": 4},
            {"model": "deepseek-ai/DeepSeek-V4-Flash"},
            {"revision": "main"},
            {"speculative_tokens": 1},
            {"modality": "image"},
        ):
            with self.assertRaises(ValueError):
                mod.simulate(dict(d, **changes), 8)
        for changes in (
            {"engram_cache_rows": -1},
            {"prefill_policy": "unknown"},
            {"engram_placement": "ssd"},
            {"rates": {**mod.RATES, "host_gbytes_s": 0}},
        ):
            with self.assertRaises(ValueError):
                mod.simulate(d, 4, **changes)
        del d["steps"]
        d["source_kind"] = "external_workload"
        with self.assertRaises(ValueError):
            mod.simulate(d, 4)
        free = mod.simulate(d, 4, fixed=False)
        self.assertIsNone(free["fixed"])
        self.assertIsNone(free["schedule_sha256"])

    def test_cli_exports_deterministic_input_and_roundtrips_evidence(self):
        self.api()
        base = [sys.executable, "-m", "uni3sim_pro", "ds41"]
        with tempfile.TemporaryDirectory() as t:
            p = Path(t)
            trace = p / "trace.json"
            first = p / "first.json"
            second = p / "replay.json"
            for args in (
                ["smoke", "--trace-out", trace, "--out", first],
                ["replay", "--trace", trace, "--out", second],
            ):
                cp = subprocess.run(
                    [
                        *base,
                        *args,
                        "--world-size",
                        "8",
                        "--prefill-policy",
                        "ced_bounded",
                    ],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(cp.returncode, 0, cp.stderr)
            self.assertEqual(first.read_bytes(), second.read_bytes())
            self.assertEqual(json.loads(trace.read_text())["revision"], REV)
