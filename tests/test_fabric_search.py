import importlib.util
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from uni3sim_pro.fabric import ROOT, Unavailable


class SearchTests(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(
            importlib.util.find_spec("uni3sim_pro.fabric_search"), "missing two-stage search"
        )
        from uni3sim_pro import fabric_search

        self.s = fabric_search

    def test_fixed_batch_template_matches_full_native_graph_and_refuses_overlapping_network(self):
        run = ROOT / "evidence/interconnect/qwen-roofline"
        r = json.loads((run / "interconnect.json").read_text())
        t = json.loads((run / "trace.json").read_text())
        template = self.s.ServiceTemplate(r, t)
        p = template.project({x["shape_id"]: x["ns"] for x in r["shapes"]})
        self.assertLess(abs(p["ttft_ns"] - t["requests"][0]["chunks"][0][0]), 50)
        self.assertLess(abs(p["output_tok_s_gpu"] - 4e9 / t["window_end_ns"]), 0.1)
        self.assertEqual(p["paper_tgs"], 2 * p["output_tok_s_gpu"])
        r["steps"][0]["calls"][1]["start_ns"] = 0
        with self.assertRaises(ValueError):
            self.s.ServiceTemplate(r, t)
        t["requests"][0]["issue_ns"] = 1
        with self.assertRaises(ValueError):
            self.s.ServiceTemplate(r, t)

    def test_two_objectives_select_union_and_report_failure_and_nonselected_truthfully(self):
        rows = [
            {"id": i, "proxy": {"tpot_ns": t, "paper_tgs": g}}
            for i, t, g in [(0, 1, 4), (1, 2, 7), (2, 3, 8), (3, 4, 6)]
        ]
        self.assertEqual(self.s.shortlist(rows, 0.25), [0, 2])
        with self.assertRaises(ValueError):
            self.s.shortlist(rows, 0)
        for grid in ([{"lanes": [1, 1]}], [{"lanes": [2]}, {"lanes": [3]}]):
            with self.assertRaises(ValueError):
                list(self.s.designs({}, grid))

    def test_exhaustive_audit_finds_surrogate_misranking_and_partial_never_claims_global_regret(self):
        run = ROOT / "evidence/interconnect/qwen-roofline"

        def native(op, f, seed):
            if f.lanes == 2:
                raise Unavailable("simulated timeout")
            return {"ns": f.lanes * 1000}

        grid = {"base": {}, "axes": [{"lanes": [1, 2, 3, 4]}], "top_fraction": 0.25}
        for budget in (None, 1):
            with TemporaryDirectory() as d:
                dest = Path(d) / "search"
                result = self.s.search(
                    grid, run, dest, native, scope="all" if budget is None else "top", budget=budget
                )
                self.assertEqual(result["candidate_count"], 4)
                if budget is None:
                    self.assertEqual(result["packet_attempted"], 4)
                    self.assertEqual(result["packet_unavailable"], 1)
                    self.assertIsNotNone(result["regret_vs_finite_packet_set_pct"])
                else:
                    self.assertEqual(result["packet_attempted"], 1)
                    self.assertIsNone(result["regret_vs_finite_packet_set_pct"])
                self.assertTrue((dest / "candidates.jsonl.gz").is_file())
                with self.assertRaises(ValueError):
                    self.s.search(grid, run, dest, native)

    def test_parallel_refinement_keeps_deterministic_candidate_identity_and_coverage(self):
        run = ROOT / "evidence/interconnect/qwen-roofline"
        grid = {"axes": [{"lanes": [1, 2, 3, 4]}], "top_fraction": 0.5}

        def native(op, f, seed):
            return {"ns": 1000 * f.lanes}

        with TemporaryDirectory() as d:
            outputs = []
            for workers in (1, 3):
                out = Path(d) / str(workers)
                summary = self.s.search(grid, run, out, native, scope="all", workers=workers)
                self.assertEqual(summary["packet_workers"], workers)
                outputs.append((out / "candidates.jsonl.gz").read_bytes())
            self.assertEqual(*outputs)
