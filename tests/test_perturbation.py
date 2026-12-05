import unittest
from copy import deepcopy

METRICS = ("p90_ttft_ns", "p90_tpot_ns", "output_tok_s")


def metrics(x):
    return dict.fromkeys(METRICS, x)


class EstimandTest(unittest.TestCase):
    def test_paired_differences_keep_negative_values_without_pooling_requests(self):
        from uni3sim_pro.perturbation import contrasts

        trials = [
            {k: metrics(v) for k, v in zip(("none", "light", "full"), x, strict=True)}
            for x in [(100, 98, 99), (10, 11, 17), (20, 24, 50)]
        ]
        rows = contrasts(trials)
        out = rows["light-none"]["p90_ttft_ns"]
        self.assertEqual(out["delta"]["median"], 1)
        self.assertEqual(out["delta"]["values"], [-2, 1, 4])
        self.assertEqual(rows["full-light"]["output_tok_s"]["delta"]["median"], 6)
        self.assertAlmostEqual(out["relative"]["median"], 0.1)

    def test_lack_of_tpot_does_not_suggest_zero_overhead(self):
        from uni3sim_pro.perturbation import contrasts

        trials = [{"none": metrics(0), "light": metrics(None), "full": metrics(3)}]
        out = contrasts(trials)
        self.assertIsNone(out["light-none"]["p90_tpot_ns"]["delta"]["median"])
        self.assertIsNone(out["full-none"]["p90_tpot_ns"]["relative"]["median"])

    def test_objective_scale_invariant_and_stable_for_zero(self):
        from uni3sim_pro.perturbation import choose, loss

        x = metrics(0)
        self.assertEqual(loss(x, x), 0)
        self.assertEqual(loss(x, metrics(1)), 2)
        self.assertEqual(
            loss(metrics(3), metrics(9)), loss(metrics(3000), metrics(9000))
        )
        self.assertIsNone(loss(metrics(None), x))
        self.assertEqual(
            choose([{"full": 0.2, "light": 0.2, "baseline": 0.2}])["name"], "baseline"
        )
        self.assertEqual(
            choose([{"full": 0.2, "light": 0.25, "baseline": 0.3}])["name"], "full"
        )
        self.assertEqual(
            choose([{"full": 0.2, "light": None, "baseline": 0.3}])["status"],
            "insufficient",
        )

    def test_unmatched_batches_do_not_provide_cost_deltas(self):
        from uni3sim_pro.perturbation import paired_batches

        score = {"members": [{"id": "a", "before": 0, "scheduled": 2}], "wall_ns": 30}
        light = [score, dict(score, members=[{"id": "b", "before": 1, "scheduled": 1}])]
        full = [dict(score, wall_ns=27)]
        out = paired_batches(light, full)
        self.assertEqual(out["matched"], 1)
        self.assertEqual(out["full_minus_light_ns"]["median"], -3)
        self.assertEqual(out["first_shape_difference"]["index"], 1)


def make_round(root, prompt=101, start=10, lag=11):
    import json
    import shutil

    from tests.test_tp8_fit import folder
    from uni3sim_pro.ds41_cli import simulate
    from uni3sim_pro.tp8_fit import read

    root.mkdir()
    old = folder(root / "old", prompt, lag)

    def save(p, data):
        p.write_text(json.dumps(data))

    for i, level in enumerate(("none", "light", "full")):
        obs = level != "none"
        full = level == "full"
        mode = "observed" if obs else "control"
        f = root / level
        shutil.copytree(old / mode, f)
        sid = str(start) + level
        t = (start + i) * 10**9
        argv = (
            ["vllm"]
            + (["--scheduler-cls", "sched"] if obs else [])
            + (["--worker-cls", "worker"] if full else [])
        )
        spec = read(old / "launch.json")[mode]
        spec.update(rank_capture=full, serve_argv=argv)
        save(f / "launch.json", spec)
        run = read(f / "session.json")
        run.update(
            session_id=sid,
            capture_level=level,
            rank_capture=full,
            started_ns=t,
            finished_ns=t + 10**8,
            warmup=True,
            disable_custom_all_reduce=False,
            budget=16,
            cap=4,
            max_len=2048,
        )
        save(f / "session.json", run)
        save(
            f / "server.json",
            {"source_kind": "synthetic_fixture", "rank_capture": full},
        )
        client = read(f / "client.json")
        client["session_id"] = client["workload"]["session_id"] = sid
        c = client["client_trace"]
        for k in ("window_start_ns", "window_end_ns"):
            c[k] += t
        for r in c["requests"]:
            for k in ("scheduled_ns", "issue_ns", "complete_ns"):
                if k in r:
                    r[k] += t
            for cell in r["chunks"]:
                cell[0] += t
            r.pop("steps", None)
        save(f / "client.json", client)
        if not obs:
            continue
        trace = read(f / "trace.json")
        trace["session_id"] = sid
        save(f / "trace.json", trace)
        save(
            f / "replay.json", simulate(trace, 8, client=client, resource_timeline=True)
        )
        for file in f.glob("*.jsonl"):
            if not full and file.name.startswith("rank-"):
                file.unlink()
                continue
            rows = [json.loads(s) for s in file.read_text().splitlines()]
            for r in rows:
                r["session_id"] = sid
                if "admissions" in r:
                    for k in (
                        "schedule_begin_ns",
                        "schedule_ns",
                        "update_begin_ns",
                        "update_end_ns",
                    ):
                        r[k] += t
                    for a in r["admissions"]:
                        a["admitted_ns"] += t
                        a["enqueue_begin_ns"] += t
            file.write_text("".join(json.dumps(x) + "\n" for x in rows))
    shutil.rmtree(old)
    return root


class ContractTest(unittest.TestCase):
    def setUp(self):
        import tempfile
        from pathlib import Path

        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.round = make_round(self.root / "one")

    def test_none_never_has_scheduler_light_has_no_workers_full_requires_eight(self):
        from uni3sim_pro.perturbation import load

        for level in ("none", "light", "full"):
            out = load(self.round / level, level)
            self.assertEqual(out["level"], level)
        (self.round / "none" / "scheduler.jsonl").touch()
        (self.round / "light" / "rank-0.jsonl").touch()
        (self.round / "full" / "rank-7.jsonl").unlink()
        for level in ("none", "light", "full"):
            with self.assertRaises(ValueError):
                load(self.round / level, level)

    def test_profile_contamination_and_stale_replay_are_rejected(self):
        from uni3sim_pro.perturbation import load

        f = self.round / "light"
        prof = f / "kernels-rank-0-batch-0.json"
        prof.touch()
        with self.assertRaises(ValueError):
            load(f, "light")
        prof.unlink()
        (f / "replay.json").write_text("{}")
        with self.assertRaises(ValueError):
            load(f, "light")

    def test_phase_rejects_reused_sessions_and_mismatched_outputs(self):
        import json

        from uni3sim_pro.perturbation import phase

        with self.assertRaises(ValueError):
            phase([self.round, self.round])
        c = self.round / "none" / "client.json"
        rows = json.loads(c.read_text())
        rows["workload"]["requests"][0]["output_ids"][0] = 124
        c.write_text(json.dumps(rows))
        with self.assertRaises(ValueError):
            phase([self.round])


class ExperimentTest(unittest.TestCase):
    def test_fit_uses_only_training_lags_and_freezes_selection_before_holdout(self):
        import tempfile
        from pathlib import Path

        from uni3sim_pro.perturbation import evaluate, fit

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            train = make_round(root / "train", 101, 10, 11)
            a = fit([train])
            saved = deepcopy(a)
            self.assertEqual(a["models"]["light"]["parameters"]["admission_lag_ns"], 11)
            self.assertEqual(a["models"]["full"]["parameters"]["admission_lag_ns"], 11)
            self.assertEqual(a["selection"]["name"], "baseline")
            hold = make_round(root / "hold", 107, 20, 61)
            r = evaluate(a, [hold])
            self.assertEqual(saved, a)
            self.assertEqual(r["selected"], "baseline")
            self.assertEqual(
                r["sessions"][0]["none"]["errors"]["inferencex"]["p90_ttft_ns"][
                    "signed"
                ]["baseline"],
                0,
            )
            self.assertFalse(r["holdout_refitted"])
            self.assertEqual(
                r["contrasts"]["inferencex"]["full-light"]["p90_tpot_ns"]["delta"][
                    "median"
                ],
                0,
            )
            with self.assertRaises(ValueError):
                evaluate(a, [train])
            a["selection"]["name"] = "full"
            with self.assertRaises(ValueError):
                evaluate(a, [hold])

    def test_previously_captured_holdout_or_shared_prompts_rejected(self):
        from uni3sim_pro.perturbation import split

        h = {
            "plan": 1,
            "prompts": ["a"],
            "sessions": ["old"],
            "begin": 1,
            "end": 100,
            "contract": 1,
            "options": {},
        }
        v = dict(h, plan=2, prompts=["b"], sessions=["new"], begin=101, end=200)
        split(h, v)
        for k, value in (
            ("begin", 99),
            ("prompts", ["a"]),
            ("sessions", ["old"]),
            ("contract", 9),
            ("options", {"cap": 8}),
        ):
            with self.assertRaises(ValueError):
                split(h, {**v, k: value})


class ReportTest(unittest.TestCase):
    def test_contribution_decomposes_increase_in_absolute_error_including_interaction(
        self,
    ):
        from uni3sim_pro.perturbation import contributions

        c = contributions(
            {"baseline": -3, "lag_only": -2, "cost_only": 4, "calibrated": 8}
        )
        self.assertEqual(c["absolute_error_change"], 5)
        self.assertEqual(c["lag"], 1.5)
        self.assertEqual(c["cost"], 3.5)
        self.assertIsNone(contributions({"baseline": None}))

    def test_summary_renders_error_magnitude_before_aggregation(self):
        from uni3sim_pro.perturbation import contrasts, render

        sess = []
        for x in (-4, 2):
            errors = {
                k: {
                    "signed": {"baseline": x * 1e6, "light": x, "full": 3 * x},
                    "actual": 0,
                }
                for k in METRICS
            }
            sess.append({"none": {"errors": {"inferencex": errors}}})
        rows = [{"none": metrics(4), "light": metrics(6), "full": metrics(2)}]
        report = {
            "hardware_run_performed": False,
            "sessions": sess,
            "contrasts": {"inferencex": contrasts(rows)},
            "selected": "light",
            "holdout": {"position_balanced": False},
            "training_price_audit": {
                "small": {"expected_calls": 4, "usable_group_samples": 0}
            },
        }
        md = render(report)
        for text in ("CPU", "3.000", "0/4", "light", "未平衡", "full-light"):
            self.assertIn(text, md)

    def test_previous_report_reconciles_training_scope_and_exact_holdout_errors(self):
        from scripts.previous_perturbation import report

        d = report()
        for m in ("ds41", "qwen4"):
            for arm in ("allowed", "disabled"):
                q = d["models"][m][arm]
                self.assertEqual(q["prices_used"], 0)
                for row in q["metrics"].values():
                    r = row["attribution"]
                    self.assertAlmostEqual(
                        r["lag"] + r["cost"], r["absolute_error_change"]
                    )
        q = d["models"]["qwen4"]["allowed"]
        self.assertLess(q["fixed_mae_ns"]["calibrated"], q["fixed_mae_ns"]["baseline"])
        self.assertGreater(
            q["metrics"]["p90_ttft_ns"]["attribution"]["absolute_error_change"], 70e6
        )
