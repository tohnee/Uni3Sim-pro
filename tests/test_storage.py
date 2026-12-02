from copy import deepcopy
import importlib.util
import unittest


class DeviceTests(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(importlib.util.find_spec("uni3sim_pro.storage"), "missing media timing model")
        from uni3sim_pro.storage import Device, catalog
        self.Device = Device
        self.profiles = catalog()

    def device(self, key, **changes):
        p = deepcopy(self.profiles[key])
        p.update(changes)
        return self.Device(p)

    def test_eight_media_serve_reads_with_accounted_bytes_on_their_own_geometry(self):
        for medium in ("DDR", "LPDDR", "HBM", "HBF", "SRAM", "3D-DRAM", "NAND", "SSD"):
            d = self.device(medium)
            with self.subTest(medium=medium):
                result = d.access("read", 0, 4096, 0)
                self.assertEqual(result["requested_bytes"], 4096)
                self.assertGreaterEqual(result["media_bytes"], 4096)
                self.assertGreater(result["end_ns"], 0)
                with self.assertRaises(ValueError):
                    d.access("read", d.capacity, 4096, 0)

    def test_dram_open_row_conflict_refresh_and_lpddr_wake(self):
        d = self.device("DDR", channels=1, dies=1, banks_per_die=1)
        first = d.access("read", 0, 64, 0)
        hit = d.access("read", 64, 64, first["end_ns"])
        conflict = d.access("read", d.p["row_bytes"], 64, hit["end_ns"])
        self.assertEqual((first["row_hits"], hit["row_hits"], conflict["row_hits"]), (0, 1, 0))
        self.assertGreater(conflict["end_ns"]-hit["end_ns"], hit["end_ns"]-first["end_ns"])
        d2 = self.device("DDR")
        self.assertGreater(d2.access("read", 0, 64, d2.p["timing"]["refresh_interval_ns"])["refresh_stall_ns"], 0)
        lp = self.device("LPDDR")
        lp.access("read", 0, 64, 0)
        self.assertGreater(lp.access("read", 0, 64, 1_000_000)["wake_ns"], 0)

    def test_banks_serve_simultaneous_sram_reads_while_same_bank_queues(self):
        def end(second):
            d = self.device("SRAM", channels=1, dies=1, banks_per_die=2)
            d.access("read", 0, 64, 0)
            return d.access("read", second, 64, 0)["end_ns"]
        self.assertLess(end(64), end(0))

    def test_stack_package_bandwidth_process_energy_and_die_geometry_change_observables(self):
        base = deepcopy(self.profiles["3D-DRAM"])
        ref = self.Device(base).access("read", 0, 4096, 0)
        slow = deepcopy(base)
        slow["package"]["shared_GB_s"] = 0.2
        slow["process"]["voltage_v"] *= 0.5
        result = self.Device(slow).access("read", 0, 4096, 0)
        self.assertGreater(result["end_ns"], ref["end_ns"])
        self.assertAlmostEqual(result["energy_pj"], ref["energy_pj"]/4)
        self.assertEqual(self.device("3D-DRAM", dies=2).capacity, 2*base["capacity_per_die_bytes"])

    def test_hbf_partial_reads_two_page_cache_and_host_write_constraints(self):
        d = self.device("HBF", channels=1, dies=1, banks_per_die=1)
        self.assertEqual(d.access("read", 0, 64, 0)["media_bytes"], 4096)
        self.assertEqual(d.access("read", 64, 64, 0)["media_bytes"], 0)
        d.access("read", 4096, 64, 0)
        d.access("read", 8192, 64, 0)
        self.assertEqual(d.access("read", 0, 64, 0)["page_hits"], 0)
        for addr, size in ((1,64),(0,63)):
            with self.assertRaises(ValueError): d.access("read", addr, size, 0)
        for addr, size in ((0,64),(4096,4096)):
            with self.assertRaises(ValueError): d.access("write", addr, size, 0)
        self.assertEqual(d.access("write", 0, 4096, 0)["erase_ops"], 1)
        self.assertEqual(d.access("write", 4096, 4096, 0)["erase_ops"], 0)
        self.assertEqual(d.access("read", 4096, 64, 0)["media_bytes"], 4096)

    def test_hbf_host_adapter_splits_crossing_read_and_preserves_each_page(self):
        d = self.device("HBF", channels=1, dies=1, banks_per_die=1)
        r = d.access("read", 4032, 128, 0)
        self.assertEqual((r["transactions"], r["media_bytes"], r["link_bytes"]), (2,8192,128))

    def test_raw_nand_requires_erase_before_programming_same_page(self):
        d = self.device("NAND")
        page = d.p["unit_bytes"]
        block = page*d.p["block_pages"]
        d.access("write", 0, page, 0)
        with self.assertRaises(ValueError): d.access("write", 0, page, 0)
        with self.assertRaises(ValueError): d.access("erase", page, block, 0)
        d.access("erase", 0, block, 0)
        self.assertEqual(d.access("write", 0, page, 0)["media_bytes"], page)

    def test_ssd_qd_one_waits_for_previous_command_and_programs_more_than_host_writes(self):
        d = self.device("SSD", queue_depth=1)
        first = d.access("write", 0, 4096, 0)
        second = d.access("read", 8192, 4096, 0)
        self.assertGreaterEqual(second["admit_ns"],first["end_ns"])
        self.assertGreater(first["media_bytes"], first["requested_bytes"])
        with self.assertRaises(ValueError): d.access("read", 1, 4096, 0)

    def test_invalid_parameters_and_backward_submission_are_rejected(self):
        for key,value in (("channels",0),("dies",True),("unit_bytes",-1)):
            with self.assertRaises(ValueError): self.device("DDR", **{key:value})
        d = self.device("HBM")
        d.access("read", 0, 64, 8)
        with self.assertRaises(ValueError): d.access("read", 0, 64, 7)
