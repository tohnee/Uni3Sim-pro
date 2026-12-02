import unittest
from copy import deepcopy
from uni3sim_pro.storage import Device, catalog


class PhysicsTests(unittest.TestCase):
    def test_four_activate_window_limits_fifth_bank_on_same_dram_rank(self):
        p=deepcopy(catalog()["DDR"])
        p.update(channels=1,dies=1,banks_per_die=8)
        p["timing"].update(act_gap_ns=3, four_act_window_ns=40)
        dev=Device(p)
        reads=[dev.access("read",64*i,64,0) for i in range(5)]
        self.assertGreaterEqual(reads[4]["end_ns"]-reads[0]["end_ns"],40)
        self.assertGreater(reads[4].get("activation_stall_ns",0),0)

    def test_full_duplex_hbf_can_send_write_to_another_channel_bank_while_read_is_in_flight(self):
        p=deepcopy(catalog()["HBF"])
        p.update(channels=1,dies=1,banks_per_die=2,block_pages=1)
        # Read page 1 on bank 1. Write page 0 on independent bank 0.
        p["timing"].update(read_ns=1000000,write_ns=100,erase_ns=100)
        d=Device(p)
        read=d.access("read",4096,4096,0)
        write=d.access("write",0,4096,0)
        self.assertLess(write["end_ns"],read["end_ns"])
