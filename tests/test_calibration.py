from copy import deepcopy
import importlib.util
import os
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]
MS = 1_000_000


def sample():
    base = 9_000 * MS
    rows, steps = [], []
    for i, key in enumerate(("a", "b")):
        t = 5 * i
        ids = [101 + i, 111 + i]
        rows.append(
            dict(
                id=key,
                scheduled_ns=base,
                issue_ns=base,
                complete_ns=base + (7 + t) * MS,
                prompt_ids=[34, 35, 36, 37],
                output_tokens=2,
                prompt_tokens=4,
                chunks=[[base + (4 + t) * MS + MS // 2, ids[:1]], [base + (6 + t) * MS + MS // 2, ids[1:]]],
                first_choice_ns=base + (4 + t) * MS + MS // 2,
                last_choice_ns=base + (6 + t) * MS + MS // 2,
            )
        )
        for j, (start, stop, gpu) in enumerate(((1 + t, 4 + t, 2), (4 + t, 6 + t, 1))):
            steps.append(
                dict(
                    id=i * 2 + j,
                    start_ns=base + start * MS,
                    release_ns=base + stop * MS,
                    runner_start_ns=base + start * MS + 100,
                    runner_end_ns=base + stop * MS - 100,
                    gpu_ns=gpu * MS,
                    gpu_start_ns=start * MS,
                    gpu_end_ns=(start + gpu) * MS,
                    members=[dict(id=key, before=4 * j, scheduled=1 if j else 4, ids=ids[j : j + 1])],
                )
            )
    return dict(
        schema=1,
        kind="synthetic_fixture",
        run_id="fixture-a",
        clock_id="fixture-clock",
        profile=dict(
            model="Qwen/Qwen3-4B",
            revision="1cfa9a7208912126459214e8b04321603b3df60c",
            vllm="0.11.0",
            gpu="fixture",
            dtype="bfloat16",
            kv_mode="resident",
            max_seqs=2,
            max_batched_tokens=64,
            max_model_len=128,
            kv_blocks=64,
            block_size=16,
            torch="fixture",
            cuda="fixture",
            driver="fixture",
            attention="FLASH_ATTN",
        ),
        window_start_ns=base,
        window_end_ns=base + 12 * MS,
        requests=rows,
        steps=steps,
        copies=[],
    )


class CalibrationTests(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(
            importlib.util.find_spec("uni3sim_pro.calibration"),
            "missing common-clock calibration and native replay",
        )
        from uni3sim_pro import calibration

        self.c = calibration

    def test_free_uses_native_scheduler_same_arrivals_and_calibrated_step_feedback(self):
        result = self.c.compare_runs(sample(), backend="conformance")
        self.assertEqual(result["source_kind"], "synthetic_fixture")
        self.assertEqual(result["fit"], "same_run_diagnostic")
        self.assertEqual(result["free_backend"], "uni3sim.ConformanceBackend")
        self.assertEqual(result["first_batch_difference"]["index"], 0)
        self.assertEqual(result["branches"]["locked_gpu"]["per_request"][1]["ttft_ns"], 6 * MS)
        self.assertEqual(result["branches"]["locked_host"]["per_request"][1]["ttft_ns"], 9 * MS)
        self.assertEqual(result["branches"]["client"]["per_request"][1]["ttft_ns"], 9 * MS + MS // 2)
        self.assertEqual(result["branches"]["free"]["p90_ttft_ns"], 2 * MS)
        self.assertEqual(result["branches"]["free"]["p90_tpot_ns"], MS)
        self.assertAlmostEqual(result["branches"]["free"]["output_tok_s"], 4 / 0.003)
        self.assertEqual(result["errors"]["free"]["p90_ttft_ns"]["signed"], -7 * MS)
        self.assertEqual(result["coverage"]["free"]["nearest"], 2)
        late = sample()
        late["requests"][1]["issue_ns"] += 5 * MS
        shifted = self.c.compare_runs(late, backend="conformance")
        self.assertEqual(shifted["coverage"]["free"]["exact"], 4)
        self.assertIsNone(shifted["first_batch_difference"])

    def test_separate_training_changes_future_batch_admission_without_using_evaluation_times(self):
        train = sample()
        train["run_id"] = "other-run"
        for s in train["steps"]:
            s["gpu_ns"] //= 2
            s["gpu_end_ns"] = s["gpu_start_ns"] + s["gpu_ns"]
        test = sample()
        test["requests"][1]["issue_ns"] += MS + MS // 2
        report = self.c.compare_runs(test, training=train, backend="conformance")
        self.assertEqual(report["fit"], "separate_run")
        self.assertEqual(report["branches"]["locked_profile"]["per_request"][0]["ttft_ns"], 2 * MS)
        self.assertEqual(report["branches"]["locked_gpu"]["per_request"][0]["ttft_ns"], 3 * MS)
        self.assertEqual(report["free_steps"][0]["end_ns"], MS)
        self.assertEqual(report["free_steps"][1]["members"][0]["id"], "a")
        self.assertEqual(len(report["free_steps"][1]["members"]), 1)
        train["profile"]["gpu"] = "another accelerator"
        with self.assertRaisesRegex(ValueError, "profile"):
            self.c.compare_runs(test, training=train, backend="conformance")

    def test_corrupt_or_incomplete_capture_is_rejected_before_scoring(self):
        for mutate in (
            lambda r: r["steps"][0]["members"][0].update(ids=[999]),
            lambda r: r["steps"][1].update(start_ns=r["steps"][0]["start_ns"]),
            lambda r: r["requests"][0].update(output_tokens=3),
            lambda r: r["steps"][0].update(gpu_ns=0),
            lambda r: r["copies"].append(
                dict(
                    request_id="missing",
                    step=0,
                    direction="D2H",
                    bytes=8,
                    gpu_ns=1,
                    gpu_start_ns=0,
                    gpu_end_ns=1,
                    job=0,
                )
            ),
        ):
            r = sample()
            mutate(r)
            with self.subTest(mutate=mutate), self.assertRaises(ValueError):
                self.c.compare_runs(r, backend="conformance")

    def test_copy_overlap_is_measured_on_device_axis_and_never_summed_into_step(self):
        r = sample()
        r["profile"]["kv_mode"] = "cpu-offload"
        r["copies"] = [
            dict(
                request_id="a",
                step=0,
                direction="D2H",
                bytes=4096,
                job=1,
                gpu_ns=2 * MS,
                gpu_start_ns=2 * MS,
                gpu_end_ns=4 * MS,
            )
        ]
        x = self.c.compare_runs(r, backend="conformance")
        self.assertEqual(x["kv"]["bytes"]["D2H"], 4096)
        self.assertEqual(x["kv"]["overlap_with_runner_ns"], MS)
        self.assertEqual(x["branches"]["locked_gpu"]["per_request"][0]["ttft_ns"], 3 * MS)
        self.assertEqual(x["kv"]["jobs"][0]["request_id"], "a")
