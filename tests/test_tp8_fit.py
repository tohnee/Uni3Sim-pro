import unittest
from copy import deepcopy

RATES = {
    "compute_tflops": 1,
    "hbm_gbytes_s": 1,
    "host_gbytes_s": 1,
    "link_gbytes_s": 1,
    "step_launch_ns": 10,
}
GROUP = list(range(8))


def op(kind="all_reduce", size=128):
    return {
        "kind": kind,
        "payload_bytes": size,
        "ranks": GROUP.copy(),
        "algorithm": "ring",
    }


def messages():
    expected = [
        {"operation": op()},
        {"operation": op("all_gather")},
        {"operation": op(size=256)},
    ]
    rows = []
    for r in range(8):
        events = [
            dict(
                **m["operation"],
                start_ns=0,
                end_ns=r + 4 + i,
                backend="custom" if i == 0 else "pynccl",
            )
            for i, m in enumerate(expected)
        ]
        rows.append({"events": events})
    return expected, rows


class DispatchFitTest(unittest.TestCase):
    def test_exact_price_and_fallback_to_link_rate(self):
        from uni3sim_pro.fabric import Operation
        from uni3sim_pro.state_timeline import StateTimeline, message_backend

        spec = {
            "backend": "tp8_sizes",
            "prices": [{"kind": "all_reduce", "input_bytes": 128, "ns": 11}],
        }
        engine = StateTimeline(8, RATES)
        usual = engine.price(Operation(**op(size=129)))
        _, engine.message_price = message_backend(spec)
        self.assertEqual(engine.price(Operation(**op())), 11)
        self.assertEqual(engine.price(Operation(**op(size=129))), usual)
        self.assertNotEqual(engine.price(Operation(**op(kind="all_gather"))), 11)
        self.assertNotEqual(engine.price(Operation(**dict(op(), ranks=(0, 1)))), 11)
        spec["prices"] *= 2
        with self.assertRaises(ValueError):
            message_backend(spec)

    def test_samples_are_group_maxima_once_per_matching_call(self):
        from uni3sim_pro.tp8_fit import message_fit

        e, rows = messages()
        other = deepcopy(rows)
        for r in other:
            for m in r["events"]:
                m["end_ns"] += 8
        model, info = message_fit([e, e], [rows, other])
        self.assertEqual(len(model["prices"]), 3)
        ar = next(
            p
            for p in model["prices"]
            if p["kind"] == "all_reduce" and p["input_bytes"] == 128
        )
        self.assertEqual(ar["ns"], 15)
        self.assertEqual(info["usable_group_samples"], 6)
        self.assertEqual(info["expected_calls"], 6)

    def test_excludes_unmatched_counts_partial_tp_and_backend_switch(self):
        from uni3sim_pro.tp8_fit import message_fit

        e, rows = messages()
        rows[3]["events"][0]["ranks"] = [0, 1]
        rows[2]["events"][1]["backend"] = "unknown"
        rows[7]["events"].pop()
        model, info = message_fit([e], [rows])
        self.assertEqual(model["prices"], [])
        self.assertEqual(info["usable_group_samples"], 0)
        e, rows = messages()
        other = deepcopy(rows)
        for r in other:
            r["events"][0]["backend"] = "pynccl"
        model, _ = message_fit([e, e], [rows, other])
        self.assertFalse(
            any(
                p["kind"] == "all_reduce" and p["input_bytes"] == 128
                for p in model["prices"]
            )
        )


def graph(n):
    # host costs 90ns, compute n ns; work overlaps until the final 15ns message
    host = {
        "id": "h",
        "after": [],
        "resource_predecessor": None,
        "resource": "host",
        "operation": None,
        "start_ns": 0,
        "end_ns": 90,
    }
    gpu = {
        "id": "g",
        "after": ["other-batch"],
        "resource_predecessor": None,
        "resource": "gpu",
        "operation": None,
        "start_ns": 0,
        "end_ns": n,
        "flops": 8000 * n,
        "hbm_bytes": 0,
    }
    link = {
        "id": "l",
        "after": ["h", "g"],
        "resource_predecessor": None,
        "resource": "fabric",
        "operation": op(),
        "start_ns": max(n, 90),
        "end_ns": max(n, 90) + 15,
    }
    return [host, gpu, link]


class ScaleTest(unittest.TestCase):
    def test_recovers_scale_and_launch_with_host_hidden_or_exposed_and_new_message_price(
        self,
    ):
        from uni3sim_pro.tp8_fit import optimize

        sizes = [8, 44, 500, 1000, 2000]
        costs = [max(90, int(2.25 * n)) + 20 + 33 for n in sizes]
        x = optimize(
            [graph(n) for n in sizes],
            costs,
            RATES,
            {"prices": [{"kind": "all_reduce", "input_bytes": 128, "ns": 20}]},
        )
        self.assertAlmostEqual(x["gpu_time_scale"], 2.25, delta=0.001)
        self.assertEqual(x["rates"]["step_launch_ns"], 33)
        self.assertEqual(x["predicted_ns"], costs)
        self.assertEqual(x["rates"]["host_gbytes_s"], 1)

    def test_identical_shapes_freeze_scale_and_outliers_do_not_move_median(self):
        from uni3sim_pro.tp8_fit import optimize

        x = optimize([graph(200)] * 4, [240, 240, 240, 900], RATES, {"prices": []})
        self.assertEqual(x["gpu_time_scale"], 1)
        self.assertEqual(x["rates"]["step_launch_ns"], 25)
        self.assertFalse(x["fit_scale"])
        self.assertEqual(x["predicted_ns"], [240] * 4)

    def test_scale_fit_requires_multiple_finite_targets(self):
        from uni3sim_pro.tp8_fit import optimize

        for targets in ([4], [5, 0], [-1, 2], [float("nan"), 2]):
            with self.assertRaises(ValueError):
                optimize([graph(200)] * len(targets), targets, RATES, {"prices": []})


def identity(sid="t", prompt_id=1):
    return {
        "contract": {
            "target": "h20",
            "model": "m",
            "revision": "r",
            "disabled": False,
            "hardware": False,
            "runtime": "v1",
        },
        "observed_session": sid,
        "control_session": sid + "-c",
        "prompt_digests": [str(prompt_id)],
        "plan_digest": "plan" + str(prompt_id),
    }


class SplitTest(unittest.TestCase):
    def test_frozen_model_does_not_transfer_sku_switch_provenance_or_runtime(self):
        from uni3sim_pro.tp8_fit import seal, validate_split

        train = identity()
        x = seal({"training": train, "parameters": {"lag_ns": 2}})
        val = identity("v", 4)
        validate_split(x, val)
        for field in train["contract"]:
            other = deepcopy(val)
            other["contract"][field] = "x"
            with self.assertRaises(ValueError):
                validate_split(x, other)
        x["parameters"]["lag_ns"] = 3
        with self.assertRaises(ValueError):
            validate_split(x, val)

    def test_holdout_prompt_and_session_disjoint_even_after_renaming(self):
        from uni3sim_pro.tp8_fit import seal, validate_split

        a = identity()
        artifact = seal({"training": a})
        b = identity("v", 3)
        for key, value in [
            ("prompt_digests", ["a", "1"]),
            ("control_session", "t"),
            ("observed_session", "t-c"),
            ("plan_digest", a["plan_digest"]),
        ]:
            with self.assertRaises(ValueError):
                validate_split(artifact, {**b, key: value})

    def test_scores_report_deterioration_without_dividing_by_zero(self):
        from uni3sim_pro.tp8_fit import errors

        base = {"p90_ttft_ns": 20, "p90_tpot_ns": 0, "output_tok_s": 5}
        pred = {"p90_ttft_ns": 15, "p90_tpot_ns": 3, "output_tok_s": 10}
        e = errors(
            base,
            {
                "baseline": pred,
                "calibrated": dict(pred, p90_ttft_ns=40, output_tok_s=6),
            },
        )
        self.assertEqual(e["p90_ttft_ns"]["signed_error"]["baseline"], -5)
        self.assertEqual(e["p90_ttft_ns"]["absolute_error_reduction"], -15)
        self.assertIsNone(e["p90_tpot_ns"]["relative_error"]["calibrated"])
        self.assertEqual(e["output_tok_s"]["absolute_error_reduction"], 4)


def folder(root, key, lag):
    import json

    from tests.test_rank_analysis import disk
    from uni3sim_pro import ds41_cli
    from uni3sim_pro.text_replay import digest

    root.mkdir()
    disk(root)

    def load(file):
        return json.loads(file.read_text())

    def dump(file, data):
        file.write_text(json.dumps(data))

    launch = load(root / "launch.json")
    launch["disable_custom_all_reduce"] = False
    prompt = [key, 12, 13]
    for mode in ("observed", "control"):
        f = root / mode
        sid = f"{mode}{key}"
        plan = load(f / "plan.json")
        plan["requests"][0].pop("text")
        plan["requests"][0]["prompt_ids"] = prompt
        launch["plan_sha256"] = digest(plan)
        dump(f / "plan.json", plan)
        client = load(f / "client.json")
        client["session_id"] = client["workload"]["session_id"] = sid
        client["workload"]["requests"][0]["prompt_ids"] = prompt
        dump(f / "client.json", client)
        dump(f / "session.json", dict(load(f / "session.json"), session_id=sid))
        if mode != "observed":
            continue
        trace = load(f / "trace.json")
        trace["session_id"] = sid
        trace["requests"][0]["prompt_ids"] = prompt
        dump(f / "trace.json", trace)
        dump(
            f / "replay.json",
            ds41_cli.simulate(trace, 8, client=client, resource_timeline=True),
        )
        for file in f.glob("*.jsonl"):
            rows = [json.loads(l) for l in file.read_text().splitlines()]
            for i, row in enumerate(rows):
                row["session_id"] = sid
                if file.name == "scheduler-batches.jsonl":
                    row["admissions"] = (
                        [
                            {
                                "id": "a",
                                "enqueue_begin_ns": lag + 9,
                                "admitted_ns": lag + 10,
                            }
                        ]
                        if not i
                        else []
                    )
            file.write_text("".join(json.dumps(x) + "\n" for x in rows))
    dump(root / "launch.json", launch)
    return root


class CalibrationTest(unittest.TestCase):
    def setUp(self):
        import tempfile
        from pathlib import Path

        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.train = folder(self.tmp / "train", 101, 11)

    def test_blind_control_uses_frozen_training_lag_not_actual_holdout_lag(self):
        from uni3sim_pro.tp8_fit import evaluate, fit

        artifact = fit(self.train)
        self.assertEqual(artifact["parameters"]["admission_lag_ns"], 11)
        hold = folder(self.tmp / "hold", 105, 61)
        orig = deepcopy(artifact)
        metrics = evaluate(artifact, hold)
        self.assertEqual(artifact, orig)
        row = metrics["control"]["inferencex"]["p90_ttft_ns"]
        self.assertEqual(
            row["predicted"]["lag_only"] - row["predicted"]["baseline"], 11
        )
        self.assertEqual(
            row["predicted"]["calibrated"] - row["predicted"]["cost_only"], 11
        )
        self.assertFalse(metrics["hardware_run_performed"])
        self.assertEqual(metrics["artifact_sha256"], artifact["sha256"])
        self.assertEqual(len(metrics["observed"]["calibrated"]["batches"]), 2)
        with self.assertRaises(ValueError):
            evaluate(artifact, self.train)

    def test_control_timestamps_never_fit_parameters(self):
        import json

        from uni3sim_pro.tp8_fit import fit

        a = fit(self.train)
        f = self.train / "control" / "client.json"
        c = json.loads(f.read_text())
        c["client_trace"]["window_end_ns"] += 100000000
        f.write_text(json.dumps(c))
        self.assertEqual(a, fit(self.train))

    def test_excludes_profiled_training_and_unobserved_admission(self):
        import json

        from uni3sim_pro.tp8_fit import fit

        p = self.train / "observed" / "kernels-rank-1-batch-0.json"
        p.touch()
        with self.assertRaisesRegex(ValueError, "profiler"):
            fit(self.train)
        p.unlink()
        p = self.train / "observed" / "scheduler-batches.jsonl"
        rows = [json.loads(x) for x in p.read_text().splitlines()]
        for r in rows:
            r.pop("admissions")
        p.write_text("".join(json.dumps(x) + "\n" for x in rows))
        with self.assertRaisesRegex(ValueError, "admission"):
            fit(self.train)


class ReplayTest(unittest.TestCase):
    def test_end_to_end_known_cost_and_admission_generalize_to_unseen_length(self):
        from tests.tp8_recovery import recover

        x = recover()
        self.assertAlmostEqual(x["fit"]["fit"]["gpu_time_scale"], 2, delta=0.001)
        self.assertEqual(x["fit"]["parameters"]["admission_lag_ns"], 120000)
        self.assertGreater(x["fit"]["fit"]["messages"]["usable_group_samples"], 0)
        actual = x["evaluation"]["control"]["inferencex"]
        for row in actual.values():
            self.assertLess(abs(row["relative_error"]["calibrated"]), 0.0001)
            self.assertGreater(row["absolute_error_reduction"], 0)

    def test_frozen_cli_runs_separate_stages_and_never_overwrites(self):
        import json
        import subprocess
        import sys
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            train = folder(root / "train", 101, 11)
            fit = root / "fit.json"
            cmd = [
                sys.executable,
                "-m",
                "uni3sim_pro.tp8_fit",
                "fit",
                str(train),
                "--out",
                str(fit),
            ]
            subprocess.run(cmd, check=True)
            art = json.loads(fit.read_text())
            self.assertNotEqual(
                subprocess.run(cmd, check=False, capture_output=True).returncode, 0
            )
            hold = folder(root / "hold", 109, 50)
            out = root / "val.json"
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "uni3sim_pro.tp8_fit",
                    "evaluate",
                    str(hold),
                    "--artifact",
                    str(fit),
                    "--out",
                    str(out),
                ],
                check=True,
            )
            self.assertEqual(
                json.loads(out.read_text())["artifact_sha256"], art["sha256"]
            )
