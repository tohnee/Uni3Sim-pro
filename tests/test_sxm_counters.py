import unittest


class CounterTests(unittest.TestCase):
    def test_weighted_l2_hits_sum_over_kernels_and_base_units_fail_closed(self):
        from uni3sim_pro.sxm_counters import parse_metrics, METERS, probe_command

        def csv(n, values, unit="byte"):
            return "\n".join(
                f"{n},my kernel,{m},{unit if i < 2 else 'sector'},{v}"
                for i, (m, v) in enumerate(zip(METERS, values))
            )

        rows = (
            "==PROF== Message\nID,Kernel Name,Metric Name,Metric Unit,Metric Value\n"
            + csv(0, [80, 20, 9, 1])
            + "\n"
            + csv(1, [400, 55, 0, 90])
        )
        result = parse_metrics(rows)
        self.assertEqual(result["dram_read_bytes"], 480)
        self.assertEqual(result["dram_write_bytes"], 75)
        self.assertEqual(result["l2_sector_hit_fraction"], 0.09)
        self.assertEqual(result["kernels"], 2)
        for bad in (
            rows.replace(",byte,", ",Kbyte,"),
            rows.replace(",sector,9", ",sector,n/a"),
            rows + "\n" + csv(1, [400, 55, 0, 90]),
            rows.rsplit("\n", 1)[0],
        ):
            with self.assertRaises(ValueError):
                parse_metrics(bad)
        command = probe_command("ncu", "python", "h20-sxm-141gb", 1, "decode", "metrics.csv")
        self.assertIn("uni3_measured/", command)
        self.assertIn("--clock-control", command)
        self.assertIn("details", command)
        self.assertEqual(command[command.index("--rank") + 1], "1")
