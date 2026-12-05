import unittest


class TestProfile(unittest.TestCase):
    def trace(self):
        def e(cat, name, a, b, **args):
            return {
                "cat": cat,
                "name": name,
                "ts": a,
                "dur": b - a,
                "pid": 141,
                "tid": 5,
                "ph": "X",
                "args": args,
            }

        def api(i, t):
            return e("cuda_runtime", "cudaLaunchKernel", t, t + 0.1, correlation=i)

        def kernel(i, name, stream, a, b, dev=0):
            return e("kernel", name, a, b, device=dev, stream=stream, correlation=i)

        return {
            "traceEvents": [
                e("user_annotation", "uni3.rank.prefetch.L1", 0, 1),
                e("user_annotation", "uni3.rank.compute.L0", 1, 8),
                e("user_annotation", "uni3.rank.all_reduce.L0", 4, 5),
                api(1, 0.2),
                api(2, 2),
                api(3, 4.2),
                api(4, 6),
                api(5, 7),
                kernel(1, "engram_lookup", 3, 10, 15),
                kernel(2, "gemm_q", 1, 10.5, 12),
                kernel(3, "custom_ar", 1, 12, 13),
                kernel(4, "gemm_o", 1, 14, 18),
                kernel(5, "ncclDevKernel", 1, 13, 14),
                kernel(999, "orphan", 1, 0, 5),
            ]
        }

    def test_physical_kernel_overlap_excludes_comm(self):
        from uni3sim_pro.rank_profile import summarize

        r = summarize(self.trace())
        self.assertEqual(r["kernel_overlap_ns"], 2500)
        self.assertEqual(r["prefetch_ns"], 5000)
        self.assertEqual(r["compute_ns"], 5500)
        self.assertEqual(
            r["classified_kernels"],
            {"prefetch": 1, "compute": 2, "communication": 2, "unassigned": 1},
        )
        self.assertEqual(r["status"], "partial")

    def test_missing_launch_link_is_unavailable(self):
        from uni3sim_pro.rank_profile import summarize

        t = self.trace()
        t["traceEvents"] = [e for e in t["traceEvents"] if e["cat"] != "cuda_runtime"]
        r = summarize(t)
        self.assertIsNone(r["kernel_overlap_ns"])
        self.assertEqual(r["status"], "unavailable")

    def test_multi_device_rejected(self):
        from uni3sim_pro.rank_profile import summarize

        t = self.trace()
        t["traceEvents"][-1]["args"]["device"] = 1
        with self.assertRaisesRegex(ValueError, "devices"):
            summarize(t)

    def test_same_stream_does_not_count_as_parallel(self):
        from uni3sim_pro.rank_profile import summarize

        t = self.trace()
        for e in t["traceEvents"]:
            if e["cat"] == "kernel":
                e["args"]["stream"] = 1
        self.assertEqual(summarize(t)["kernel_overlap_ns"], 0)

    def test_profiler_lifecycle_only_for_selected_batch(self):
        import tempfile
        from contextlib import contextmanager
        from pathlib import Path

        from uni3sim_pro.rank_capture import Recorder

        from .test_rank_capture import MEMBERS, FakeCuda

        c = FakeCuda()
        r = Recorder(
            c,
            session_id="demo",
            family="qwen4",
            rank=2,
            world_size=8,
            device_uuid="u",
            source_kind="cpu_fixture",
        )
        calls = []

        class Profile:
            def start(self):
                calls.append("start")

            def stop(self):
                calls.append("stop")

            def export_chrome_trace(self, path):
                Path(path).write_text("{}")

        @contextmanager
        def scope(name):
            calls.append(name)
            yield

        with tempfile.TemporaryDirectory() as d:
            r.configure_profiler({1}, Path(d), Profile, scope)
            for i in range(3):
                r.begin(MEMBERS)
                with r.span("prefetch", layer=1):
                    c.advance(25)
                meta = r.finish()
                self.assertEqual(
                    meta.get("profiler_trace"),
                    "kernels-rank-2-batch-1.json" if i == 1 else None,
                )
            self.assertEqual(calls, ["start", "uni3.rank.prefetch.L1", "stop"])
            self.assertTrue((Path(d) / "kernels-rank-2-batch-1.json").is_file())
