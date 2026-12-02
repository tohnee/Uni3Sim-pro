import copy
import unittest


class ReleaseFixtureTests(unittest.TestCase):
    def test_release_evidence_requires_both_heldout_profiles_and_disallows_hardware_claim(self):
        from scripts.check_interconnect_release import verify_sxm_fixtures
        from uni3sim_pro.sxm_model import cases

        models = {
            k: {b: {"output_tok_s": {"percent": 1.2}} for b in ("free", "locked_profile")}
            for k in ("operators", "service_adjusted")
        }
        targets = {
            k: dict(
                holdout={"qkv": {"n_cases": 7}},
                train_cells=len(cases("train")),
                holdout_cells=len(cases("holdout")),
                arms={a: models for a in ("on", "off")},
            )
            for k in ("h20-sxm-141gb", "h100-sxm-80gb")
        }
        comparison = dict(
            source_kind="synthetic_fixture",
            hardware_run_performed=False,
            observed_h100_over_h20=None,
            targets=targets,
        )
        result = verify_sxm_fixtures(comparison, comparison)
        self.assertEqual(result["train_cells"], len(cases("train")))
        self.assertEqual(result["holdout_cells"], len(cases("holdout")))
        for key, value in (
            ("hardware_run_performed", True),
            ("targets", {}),
            ("source_kind", "cuda"),
            ("observed_h100_over_h20", {}),
        ):
            bad = copy.deepcopy(comparison)
            bad[key] = value
            with self.assertRaises(ValueError):
                verify_sxm_fixtures(bad, bad)
