import itertools
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from tests.sxm_fixture import measurement
from uni3sim_pro.integration import ColdRestore
from uni3sim_pro.sxm_model import Bank, NodeCosts, cases, fit, step_ops
from uni3sim_pro.sxm_probe import attention_layout

ROOT = Path(__file__).resolve().parents[1]


class MixedLayoutTests(unittest.TestCase):
    def attention(self, shape):
        (key,) = [k for k in step_ops(shape) if k[0].startswith("mixed")]
        return key

    def test_cached_prefix_changes_kernel_geometry_and_training_price(self):
        a = self.attention((("p", 0, 16), ("d", 511, 1)))
        b = self.attention((("p", 1024, 16), ("d", 511, 1)))
        self.assertNotEqual(a, b)
        self.assertEqual(attention_layout(b), ([16, 1], [1040, 512]))
        self.assertIn(b, cases("train"))
        bank = Bank(fit(*(measurement("h20-sxm-141gb", split) for split in ("train", "holdout"))))
        self.assertEqual(bank.estimate(b)[1], "exact")
        self.assertGreater(bank.estimate(b)[0][0], bank.estimate(a)[0][0])

    def test_every_member_survives_unequal_counts_and_chunk_sizes(self):
        shape = (("d", 127, 1), ("p", 1024, 4), ("p", 8, 16), ("p", 0, 1))
        key = self.attention(shape)
        q, k = attention_layout(key)
        self.assertCountEqual(zip(q, k), [(1, 128), (4, 1028), (16, 24), (1, 1)])
        self.assertEqual(key, self.attention(tuple(reversed(shape))))
        self.assertFalse(set(cases("train")) & set(cases("holdout")))

    def test_published_v1_profiles_can_price_unseen_ragged_layout_explicitly(self):
        from tests.sxm_fixture import measurement

        rows = [measurement("h20-sxm-141gb", s) for s in ("train", "holdout")]
        for row in rows:
            row.pop("mixed_layout_grid", None)
            row["rows"] = [r for r in row["rows"] if r["case"][0] != "mixed_layout"]
        bank = Bank(fit(*rows))
        new = (("p", 3000, 9), ("p", 1, 5), ("d", 63, 1))
        old = (("p", 10, 9), ("p", 1, 5), ("d", 63, 1))
        self.assertNotEqual(NodeCosts(bank).lookup(new)[0], NodeCosts(bank).lookup(old)[0])
        self.assertIn("layout", bank.estimate(self.attention(new))[1])

    def test_matched_ablation_reprices_every_heterogeneous_holdout_with_the_old_key(self):
        profile = fit(*(measurement("h20-sxm-141gb", s) for s in ("train", "holdout")))
        ablation = profile.get("mixed_holdout_comparison", {})
        self.assertEqual(ablation.get("cases"), 9)
        self.assertEqual(len(ablation["rows"]), 9)
        legacy = NodeCosts(Bank(profile), legacy_mixed=True)
        self.assertEqual(
            legacy.lookup((("p", 0, 16), ("d", 511, 1)))[0],
            legacy.lookup((("p", 1024, 16), ("d", 511, 1)))[0],
        )
        self.assertTrue(
            any(r["legacy_predicted_ns"] != r["per_request_predicted_ns"] for r in ablation["rows"])
        )


class ColdRankTests(unittest.TestCase):
    def run_step(self, folder, *, links="independent", rates=(8, 8), policy="once", repeats=1):
        path = Path(folder) / "spec.json"
        report = Path(folder) / "transfers.json"
        path.write_text(
            json.dumps(
                {
                    "model": {"num_hidden_layers": 36, "num_key_value_heads": 8, "head_dim": 128},
                    "element_bytes": 2,
                    "cold_tokens": 4,
                    "medium": "HBF",
                    "topology": "cascade",
                    "policy": policy,
                    "tensor_parallel": 2,
                    "link_scope": links,
                    "link_gbytes_s": rates,
                    "request_ids": ["q"],
                    "prompt_lengths": {"q": 4},
                    "journal": str(report),
                }
            )
        )
        restore = ColdRestore(path)
        ready = 0.0
        for i in range(repeats):
            request = SimpleNamespace(request_id="q", phase="decode", computed_tokens=4 + i)
            step = SimpleNamespace(schedule=SimpleNamespace(step_id=str(i), requests=[request]))
            ready = restore.ready(step, ready)
        restore.finish()
        return json.loads(report.read_text()), round(ready * 1e9)

    def test_independent_links_overlap_and_decode_waits_for_slower_owner(self):
        with tempfile.TemporaryDirectory() as d:
            run, ready = self.run_step(d, rates=(2, 16), repeats=2)
        self.assertEqual(len(run["transfers"]), 2)
        a, b = sorted(run["transfers"], key=lambda r: r["rank"])
        self.assertEqual([a["bytes"], b["bytes"]], [294912, 294912])
        self.assertEqual(run["kv_bytes_per_token_per_rank"], 73728)
        self.assertEqual(ready, a["end_ns"])
        self.assertGreater(ready, b["end_ns"])
        spans = [next(e for e in r["events"] if e["medium"] == "bridge") for r in (a, b)]
        self.assertEqual(spans[0]["issue_ns"], spans[1]["issue_ns"])

    def test_shared_link_serializes_shards_and_forced_copies_repeat(self):
        with tempfile.TemporaryDirectory() as d:
            run, ready = self.run_step(d, links="shared", rates=(8,), policy="each-decode", repeats=2)
            _, independent = self.run_step(d, rates=(8, 8), policy="each-decode", repeats=2)
        self.assertEqual(len(run["transfers"]), 4)
        intervals = sorted(
            (e["issue_ns"], e["end_ns"])
            for r in run["transfers"]
            for e in r["events"]
            if e["medium"] == "bridge"
        )
        self.assertTrue(all(a[1] <= b[0] for a, b in itertools.pairwise(intervals)))
        self.assertGreater(ready, independent)

    def test_serving_entry_selects_two_physical_shards_on_real_tp2_graph(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "run"
            p = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "uni3sim_pro",
                    "simulate",
                    "--cap",
                    "2",
                    "--interconnect",
                    "config/interconnect-h200.json",
                    "--network-backend",
                    "roofline",
                    "--storage",
                    "HBF",
                    "--out",
                    str(out),
                ],
                cwd=ROOT,
                check=False,
                capture_output=True,
                text=True,
            )
            self.assertEqual(p.returncode, 0, p.stderr[-800:])
            row = json.loads((out / "storage.json").read_text())
            self.assertEqual(row.get("tensor_parallel"), 2)
            self.assertCountEqual(
                [(t["rank"], t["bytes"]) for t in row["transfers"]], [(0, 294912), (1, 294912)] * 2
            )
