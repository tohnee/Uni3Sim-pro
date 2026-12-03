import importlib.util
import itertools
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


class DSparkVerifierTests(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(
            importlib.util.find_spec("uni3sim_pro.dspark_verifier"),
            "missing independent DSpark block verifier",
        )
        from uni3sim_pro.dspark_verifier import verify_block, verify_greedy

        self.block = verify_block
        self.greedy = verify_greedy

    def test_later_draw_can_accept_entire_block_after_failed_earlier_draw(self):
        r = self.block(
            [0, 0],
            [[0.4, 0.6], [0.9, 0.1], [0.2, 0.8]],
            [[0.8, 0.2], [0.1, 0.9]],
            [0.99, 0.7],
            0.75,
        )
        self.assertEqual(r["raw_sampled_ids"], [0, 0, 1])
        self.assertEqual(r["accepted_count"], 2)
        self.assertAlmostEqual(r["thresholds"][0], 0.35 / 0.85)
        self.assertEqual(r["thresholds"][1], 1)
        self.assertEqual(r["tail_distribution"], [0.2, 0.8])

    def test_residual_scales_target_by_previous_prefix_ratio(self):
        r = self.block(
            [0, 0],
            [[0.4, 0.3, 0.3], [0.1, 0.3, 0.6], [1, 0, 0]],
            [[0.8, 0.1, 0.1], [0.6, 0.3, 0.1]],
            [0.2, 0.8],
            0.02,
        )
        self.assertEqual(r["accepted_count"], 1)
        self.assertEqual(r["tail_distribution"], [0, 0, 1])
        self.assertEqual(r["raw_sampled_ids"], [0, 2])

    def test_exact_two_token_distribution_with_conditional_draft_and_target(self):
        # Enumerate both proposals, every partition of each independent uniform,
        # and every residual outcome. Continue from target if the round emits one token.
        p0, q0 = [0.3, 0.7], [0.8, 0.2]
        p1, q1 = [[0.8, 0.2], [0.2, 0.8]], [[0.4, 0.6], [0.7, 0.3]]
        masses = {(a, b): 0.0 for a, b in itertools.product(range(2), repeat=2)}
        for a, b in masses:
            args = ([a, b], [p0, p1[a], [0.5, 0.5]], [q0, q1[a]])
            thresholds = self.block(*args, [0.5, 0.5], 0.5)["thresholds"]
            intervals = [[(t / 2, t), ((1 + t) / 2, 1 - t)] for t in thresholds]
            for (u, du), (v, dv) in itertools.product(*intervals):
                if du * dv == 0:
                    continue
                r = self.block(*args, [u, v], 0.5)
                base = q0[a] * q1[a][b] * du * dv
                for z, pz in enumerate(r["tail_distribution"]):
                    emitted = [a, b][: r["accepted_count"]] + [z]
                    if len(emitted) == 1:
                        for y, py in enumerate(p1[z]):
                            masses[z, y] += base * pz * py
                    else:
                        masses[tuple(emitted[:2])] += base * pz
        for (a, b), mass in masses.items():
            self.assertAlmostEqual(mass, p0[a] * p1[a][b], places=12)

    def test_greedy_oracle_and_invalid_vocabulary_distributions(self):
        self.assertEqual(self.greedy([9, 8], [9, 3, 7]), (1, 3))
        self.assertEqual(self.greedy([9, 8], [9, 8, 7]), (2, 7))
        self.assertEqual(self.greedy([], [7]), (0, 7))
        with self.assertRaises(ValueError):
            self.greedy([9, 8], [9, 3])
        for targets, drafts, u in (
            ([[0.3, 0.6], [1, 0]], [[0.5, 0.5]], 0.5),
            ([[0, 1], [1, 0]], [[0, 1]], 0.5),
            ([[0.3, 0.7], [1, 0]], [[0.5, 0.5]], 1.5),
            ([[0.3, 0.7], [1, 0]], [[0.5, 0.25, 0.25]], 0.5),
        ):
            with (
                self.subTest(targets=targets, drafts=drafts, u=u),
                self.assertRaises(ValueError),
            ):
                self.block([0], targets, drafts, [u], 0.5)

    def test_shipped_scenario_cli_emits_reproducible_verifier_evidence(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "result.json"
            proc = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "uni3sim_pro.dspark_verifier",
                    "--input",
                    "config/dspark-block-example.json",
                    "--out",
                    str(out),
                ],
                capture_output=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            result = json.loads(out.read_text())
            self.assertFalse(result["hardware_run_performed"])
            self.assertEqual(result["raw_sampled_ids"], [0, 0, 1])
