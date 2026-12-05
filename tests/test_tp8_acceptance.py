import json
import tempfile
import unittest
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch


class FixtureTest(unittest.TestCase):
    def test_chunks_only_emit_after_prompt(self):
        from tests.glm_loopback_server import verification_rounds

        rows = list(verification_rounds(2055, 4, 0, budget=256))
        self.assertEqual([r[1] for r in rows[:9]], [256] * 8 + [7])
        self.assertEqual([r[3] for r in rows], [[]] * 8 + [[8], [9], [10], [11]])

    def test_2052_fixture_exercises_nonprefix_window(self):
        from tests.qwen4_observe_fixture import make_observations

        obs = make_observations([{"id": "long", "before": 2050, "scheduled": 2}])
        for layer in obs["qsa"].values():
            self.assertEqual(layer[0], list(range(512)))
            self.assertEqual(layer[1], list(range(1, 513)))

    def run_worker(self, tmp, disabled):
        import io

        from tests.rank_loopback_workers import run

        members = [{"id": "s", "before": 0, "scheduled": 1}]
        env = {
            "UNI3SIM_RANK_FAMILY": "ds41",
            "UNI3SIM_DS41_SESSION_ID": "sid",
            "UNI3SIM_DS41_JOURNAL": str(tmp / "scheduler.jsonl"),
            "UNI3SIM_RANK_PROFILE_BATCHES": "0",
        }
        with (
            patch.dict("os.environ", env),
            patch("sys.stdin", io.StringIO(json.dumps(members) + "\n")),
            patch("sys.stdout", io.StringIO()),
        ):
            run(2, disabled)
        return json.loads((tmp / "rank-2.jsonl").read_text())

    def test_worker_changes_dispatched_backend(self):
        for off, backend in ((False, "custom"), (True, "torch_nccl")):
            with tempfile.TemporaryDirectory() as tmp:
                self.assertEqual(
                    self.run_worker(Path(tmp), off)["events"][0]["backend"], backend
                )

    def test_worker_profiles_correlated_kernels_and_binds_trace(self):
        from uni3sim_pro.rank_profile import summarize

        with tempfile.TemporaryDirectory() as tmp:
            row = self.run_worker(Path(tmp), False)
            raw = (Path(tmp) / row["profiler_trace"]).read_bytes()
            self.assertEqual(row["profiler_sha256"], sha256(raw).hexdigest())
            prof = json.loads(raw)
            self.assertEqual(prof["source_kind"], "cpu_fixture")
            self.assertEqual(summarize(prof)["device"], "2")
            self.assertTrue(0 < summarize(prof)["kernel_overlap_ns"] < 270)


def bundle(disabled=False):
    ar = {
        "kind": "all_reduce",
        "payload_bytes": 65536,
        "output_bytes": 65536,
        "backend": "pynccl" if disabled else "custom",
        "api": "all_reduce",
        "ranks": list(range(8)),
        "start_ns": 0,
        "end_ns": 12 if disabled else 9,
        "core_start_ns": 1,
        "core_end_ns": 5,
    }
    ag = {
        **ar,
        "kind": "all_gather",
        "api": "all_gather",
        "payload_bytes": 12,
        "output_bytes": 96,
        "backend": "pynccl",
    }
    rows = [
        {"rank": r, "events": [dict(ar), dict(ag, end_ns=10 + r)]} for r in range(8)
    ]
    return {(("x", 0, 1),): rows}


class DispatchTest(unittest.TestCase):
    def run_switch(self, enabled=None, disabled=None):
        from uni3sim_pro.tp8_acceptance import compare_switch

        return compare_switch(enabled or bundle(), disabled or bundle(True))

    def test_counts_collectives_per_group_and_compares_slowest_rank(self):
        r = self.run_switch()
        self.assertEqual(r["status"], "pass")
        self.assertEqual(r["matched_batches"], 1)
        pair = r["comparisons"]["all_reduce"][0]
        self.assertEqual(pair["disabled_minus_allowed_ns"], 3)
        self.assertEqual(pair["pairs"], 1)
        self.assertEqual(pair["input_bytes"], 65536)
        self.assertEqual(r["comparisons"]["all_gather"][0]["allowed_median_ns"], 17)
        self.assertEqual(r["comparisons"]["all_gather"][0]["allowed_core_median_ns"], 4)

    def test_custom_off_hit_or_incorrect_gather_output_fails(self):
        self.assertEqual(self.run_switch(disabled=bundle())["all_reduce"], "fail")
        b = bundle()
        next(iter(b.values()))[5]["events"][1]["output_bytes"] = 12
        self.assertEqual(self.run_switch(b)["all_gather"], "fail")

    def test_default_fallback_does_not_prove_switch(self):
        self.assertEqual(self.run_switch(bundle(True))["all_reduce"], "unknown")

    def test_missing_or_unknown_ag_not_imputed(self):
        for case in ("missing", "unknown", "missing_output"):
            b = bundle()
            for row in next(iter(b.values())):
                e = row["events"][1]
                if case == "missing":
                    e["kind"] = "gather"
                elif case == "unknown":
                    e["backend"] = "unknown"
                else:
                    e["output_bytes"] = None
            self.assertEqual(self.run_switch(b)["all_gather"], "unknown")

    def test_rank_or_payload_divergence_forbids_pairing(self):
        b = bundle()
        next(iter(b.values()))[6]["events"][0]["backend"] = "flashinfer"
        r = self.run_switch(b)
        self.assertEqual(r["all_reduce"], "fail")
        self.assertFalse(r["comparisons"]["all_reduce"])
        r = self.run_switch({(("x", 0, 2),): next(iter(bundle().values()))})
        self.assertEqual(r["status"], "unknown")
        self.assertFalse(r["comparisons"]["all_reduce"])

    def test_changed_sequence_disables_timing_pairs(self):
        b = bundle(True)
        for row in next(iter(b.values())):
            row["events"].reverse()
        self.assertEqual(
            self.run_switch(disabled=b)["first_sequence_mismatch"]["index"], 0
        )
        self.assertFalse(self.run_switch(disabled=b)["comparisons"]["all_reduce"])


class ProfileTest(unittest.TestCase):
    def sample(self, tmp):
        from tests.test_tp8_acceptance import FixtureTest

        row = FixtureTest.run_worker(self, tmp, False)
        name = row["profiler_trace"]
        path = tmp / name
        return row, path

    def test_kernel_window_distinct_from_synthetic_calls(self):
        from uni3sim_pro.tp8_acceptance import profile_row

        with tempfile.TemporaryDirectory() as temp:
            row, p = self.sample(Path(temp))
            r = profile_row(p.parent, row)
            self.assertEqual(r["scope_overlap_ns"], 270)
            self.assertEqual(r["kernel_overlap_ns"], 135)
            self.assertEqual(r["status"], "pass")

    def test_missing_kernel_evidence_is_unknown(self):
        from uni3sim_pro.tp8_acceptance import profile_row

        with tempfile.TemporaryDirectory() as temp:
            row, p = self.sample(Path(temp))
            p.unlink()
            self.assertEqual(profile_row(p.parent, row)["status"], "unknown")
            p.write_text('{"source_kind":"cpu_fixture","traceEvents":[]}')
            row["profiler_sha256"] = sha256(p.read_bytes()).hexdigest()
            self.assertIsNone(profile_row(p.parent, row)["kernel_overlap_ns"])

    def test_wrong_rank_name_or_digest_is_rejected(self):
        from uni3sim_pro.tp8_acceptance import profile_row

        with tempfile.TemporaryDirectory() as temp:
            row, p = self.sample(Path(temp))
            with self.assertRaises(ValueError):
                profile_row(p.parent, dict(row, rank=4))
            with self.assertRaises(ValueError):
                profile_row(p.parent, dict(row, profiler_sha256="s"))

    def test_absent_rank_precludes_profile_acceptance(self):
        from uni3sim_pro.tp8_acceptance import profile

        with tempfile.TemporaryDirectory() as temp:
            row, p = self.sample(Path(temp))
            rows = [
                dict(row, rank=i, profiler_trace=None) if i != 2 else row
                for i in range(8)
            ]
            self.assertEqual(profile(p.parent, {"batch": rows})["status"], "unknown")


class QwenTest(unittest.TestCase):
    def example(self):
        from tests.test_qwen4_observe import joined
        from uni3sim_pro.qwen4_observe import enrich_qwen

        data, rows = joined()
        _, summary = enrich_qwen(data, rows)
        return summary

    def test_short_has_no_clipped_rows_and_is_unknown(self):
        from uni3sim_pro.tp8_acceptance import qwen_boundary

        s = self.example()
        self.assertEqual(qwen_boundary(s, 9)["status"], "unknown")
        self.assertEqual(qwen_boundary(s, 2055)["status"], "unknown")

    def test_coverage_requires_both_phases(self):
        from uni3sim_pro.tp8_acceptance import qwen_boundary

        s = self.example()
        for phase, layers in s["qsa"]["by_phase_layer"].items():
            for l in layers.values():
                l["budget_limited_rows"] = 1
            s["qsa"]["budget_limited_rows"] += 80
            if phase == "prefill":
                self.assertEqual(qwen_boundary(s, 2055)["status"], "unknown")
        self.assertEqual(qwen_boundary(s, 2055)["status"], "pass")
        for kind, k in [("qsa", "cardinality_mismatches"), ("moe", "rank_mismatches")]:
            s[kind][k] += 1
            self.assertEqual(qwen_boundary(s, 2055)["status"], "fail")
            s[kind][k] -= 1
        s["moe"]["missing_layer_batches"] += 1
        self.assertEqual(qwen_boundary(s, 2055)["status"], "unknown")


def session(disabled=False, tag="a", has_profile=False, family="ds41"):
    from uni3sim_pro import ds41_model, qwen4_model

    model = ds41_model if family == "ds41" else qwen4_model
    return {
        "configuration": {
            "model": model.MODEL,
            "revision": model.REVISION,
            "world_size": 8,
            "target": "h20-sxm-141gb",
            "hardware_run_performed": False,
            "devices": list(range(8)),
        },
        "disable": disabled,
        "ids": [tag, tag + "c"],
        "plan": "one",
        "order": ["control", "observed"],
        "warmup": False,
        "outputs": {"a": [1, 2]},
        "cohort": "one",
        "control_match": True,
        "issues_ns": {"a": 40 if disabled else 10},
        "control_issues_ns": {"a": 3},
        "max_prompt_tokens": 5,
        "boundary": None,
        "is_profile": has_profile,
        "groups": bundle(disabled),
        "reference": None,
        "control_scores": {
            "p90_ttft_ns": 30 if disabled else 10,
            "p90_tpot_ns": 30,
            "output_tok_s": 12,
        },
        "profile": {"status": "pass"} if has_profile else {"status": "unknown"},
    }


class PlanTest(unittest.TestCase):
    def setUp(self):
        from uni3sim_pro.tp8_acceptance import evaluate

        self.fn = evaluate
        self.runs = [session(), session(True, "b"), session(False, "p", True)]

    def test_full_switch_trial(self):
        report = self.fn(*self.runs)
        self.assertEqual(report["status"], "pass")
        self.assertFalse(report["hardware_run_performed"])
        self.assertEqual(report["control_metric_delta"]["p90_ttft_ns"], 20)
        self.assertEqual(report["observed_issue_delta_ns"], {"a": 30})

    def test_mismatched_flags_or_reused_roles_rejected(self):
        for key, val in [
            ("disable", False),
            ("ids", ["ac", "new"]),
            ("plan", "other"),
            ("cohort", "other"),
            ("warmup", True),
            ("is_profile", True),
            ("configuration", {}),
        ]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.fn(self.runs[0], {**self.runs[1], key: val}, self.runs[2])

    def test_output_mismatch_disables_paired_values(self):
        r = self.fn(self.runs[0], dict(self.runs[1], outputs={}), self.runs[2])
        self.assertEqual(r["status"], "fail")
        self.assertIsNone(r["control_metric_delta"])
        self.assertEqual(r["dispatch"]["comparisons"]["all_reduce"], [])

    def test_separate_profile_must_be_same_plan_and_no_reused_control(self):
        for name, val in [
            ("plan", "different"),
            ("disable", True),
            ("ids", ["bc", "p"]),
        ]:
            with self.assertRaises(ValueError):
                self.fn(*self.runs[:2], {**self.runs[2], name: val})
        self.assertEqual(self.fn(*self.runs[:2], None)["status"], "unknown")

    def test_qwen_requires_separate_long_observation(self):
        runs = [
            session(family="qwen4"),
            session(True, "b", family="qwen4"),
            session(False, "p", True, "qwen4"),
        ]
        self.assertEqual(self.fn(*runs)["status"], "unknown")
        boundary = dict(
            session(False, "long", family="qwen4"), boundary=QwenTest().example()
        )
        self.assertEqual(self.fn(*runs, boundary)["status"], "unknown")

    def test_load_existing_archive(self):
        from uni3sim_pro.tp8_acceptance import load

        p = Path(__file__).resolve().parents[1] / "evidence/rank-observation/qwen4"
        r = load(p)
        self.assertEqual(r["configuration"]["world_size"], 8)
        self.assertEqual(len(r["groups"]), 8)
        self.assertEqual(r["boundary"]["moe"]["rows"], 7040)
        self.assertFalse(r["is_profile"])


class CommandTest(unittest.TestCase):
    def test_recomputes_without_overwriting_original(self):
        import sys

        from uni3sim_pro.tp8_acceptance import main

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dst = root / "verified.json"
            (root / "boundary").mkdir()
            with (
                patch(
                    "uni3sim_pro.tp8_acceptance.acceptance",
                    return_value={"status": "unknown"},
                ) as accept,
                patch.object(sys, "argv", ["tp8_acceptance", tmp, "--out", str(dst)]),
            ):
                main()
                self.assertEqual(json.loads(dst.read_text())["status"], "unknown")
                accept.assert_called_once_with(
                    root / "train-allowed",
                    root / "train-disabled",
                    root / "profile",
                    root / "boundary",
                )
                with self.assertRaises(FileExistsError):
                    main()
