import copy
import unittest
from tests.sxm_fixture import measurement
from uni3sim_pro.sxm_model import fit, Bank


class EvidenceTests(unittest.TestCase):
    def test_relabelled_fixture_cannot_be_fit_as_device_measurement(self):
        a, b = [measurement("h20-sxm-141gb", s) for s in ("train", "holdout")]
        for sample in (a, b):
            sample["source_kind"] = "cuda"
        with self.assertRaises(ValueError):
            fit(a, b)

    def test_loaded_profile_cannot_have_an_incomplete_or_nonpositive_price_table(self):
        profile = fit(*(measurement("h100-sxm-80gb", s) for s in ("train", "holdout")))
        for field in ("duplicate", "negative", "missing", "category", "geometry"):
            x = copy.deepcopy(profile)
            if field == "duplicate":
                x["training_cells"].append(x["training_cells"][0])
            if field == "negative":
                x["training_cells"][0]["gpu_p50_by_rank_ns"] = [-1, 0]
            if field == "missing":
                x["training_cells"].pop()
            if field == "category":
                x["hardware_run_performed"] = True
            if field == "geometry":
                x["machine"]["architecture"][1]["pci_device_id"] = "0x233110de"
            with self.subTest(field=field), self.assertRaises(ValueError):
                Bank(x)
