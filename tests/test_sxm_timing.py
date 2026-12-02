import unittest


class TimingTests(unittest.TestCase):
    def test_window_uses_earliest_device_start_and_latest_device_end(self):
        from uni3sim_pro.sxm_probe import elapsed_window_ns

        class Event:
            def __init__(self, t):
                self.t = t

            def elapsed_time(self, other):
                return (other.t - self.t) / 1e6

        anchor = Event(100)
        self.assertEqual(elapsed_window_ns(anchor, [(Event(300), Event(550)), (Event(320), Event(780))]), 480)
        self.assertEqual(elapsed_window_ns(anchor, [(Event(100), Event(550))]), 450)
