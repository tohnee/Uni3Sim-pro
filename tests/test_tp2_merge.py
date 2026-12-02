import unittest

from tests.tp2_fixture import journals


class MergeTests(unittest.TestCase):
    def merge(self, *args):
        from uni3sim_pro.tp2_merge import merge

        return merge(*args)

    def test_critical_rank_does_not_compare_absolute_cuda_clocks(self):
        from uni3sim_pro.calibration import measured_traces

        w, s, r = journals()
        raw = self.merge(w, s, r[::-1])
        self.assertEqual(len(raw["steps"]), 4)
        step = raw["steps"][0]
        self.assertEqual(step["gpu_ns"], max(j[1]["gpu_ns"] for j in r))
        self.assertEqual(step["critical_rank"], 1)
        self.assertEqual(step["host_start_skew_ns"], 700)
        self.assertEqual(len(step["rank_steps"][0]["ops"]), 74)
        self.assertEqual(raw["profile"]["devices"][0]["uuid"], "fixture-h200-0")
        self.assertEqual(measured_traces(raw)[0]["allocated_gpus"], 2)
        self.assertEqual(measured_traces(raw)[0]["output_denominator_gpus"], 2)
        self.assertEqual(raw["copies"], [])

    def test_incomplete_or_incompatible_rank_records_cannot_produce_scores(self):
        cases = [
            lambda w, s, r: r[1].pop(),
            lambda w, s, r: r[0].pop(2),
            lambda w, s, r: r[1][1]["ops"].pop(),
            lambda w, s, r: r[1][1]["batch"].pop(),
            lambda w, s, r: r[1][0].update(clock_id="another-host"),
            lambda w, s, r: r[1][0]["device"].update(uuid=r[0][0]["device"]["uuid"]),
            lambda w, s, r: r[1][3].update(id=1),
            lambda w, s, r: r[0][1]["ops"][-1].update(output_bytes=303872),
            lambda w, s, r: r[0][1]["ops"][-1].update(core_end_ns=1000000000),
            lambda w, s, r: s[0]["profile"].update(custom_all_reduce="off"),
            lambda w, s, r: s[0]["profile"].update(target="h20"),
            lambda w, s, r: r[1][0].update(source_kind="vllm_cuda"),
        ]
        for i, mutate in enumerate(cases):
            with self.subTest(case=i):
                w, s, r = journals()
                mutate(w, s, r)
                with self.assertRaises(ValueError):
                    self.merge(w, s, r)
