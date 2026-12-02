import copy
import json
import subprocess
import sys
import unittest
from tests.tp2_fixture import journals
from uni3sim_pro.calibration import kv_summary
from uni3sim_pro.tp2_merge import merge


def eviction():
    w, s, r = journals("off", "train", "h20-sxm-141gb")
    s[0]["profile"].update(kv_mode="cpu-offload", prefix_caching=True)
    for rank, j in enumerate(r):
        start = j[1]["gpu_start_ns"]
        for job, (direction, offset) in enumerate((("H2D", -200), ("D2H", 500))):
            a = start + offset
            c = dict(
                rank=rank,
                request_id=w["requests"][0]["id"],
                step=0 if job == 0 else None,
                direction=direction,
                bytes=1179648,
                job=job,
                gpu_start_ns=a,
                gpu_end_ns=a + 400,
                gpu_ns=400,
            )
            j.insert(-1, dict(kind="copy", copy=c))
    return w, s, r


class TPOffloadTests(unittest.TestCase):
    def test_only_rank_local_clocks_overlap_and_shard_traffic_joins(self):
        raw = merge(*eviction())
        out = kv_summary(raw)
        self.assertEqual(out["bytes"], {"H2D": 2359296, "D2H": 2359296})
        self.assertEqual([r["overlap_with_runner_ns"] for r in out["per_rank"]], [600, 600])
        self.assertEqual(out["sum_overlap_runner_rank_ns"], 1200)
        self.assertIsNone(out["overlap_with_runner_ns"])
        self.assertEqual([c["job"] for c in raw["copies"]], [0, 1, 0, 1])
        for mut in ("rank", "duplicate", "missing_shard", "resident", "foreign", "wrong_bytes"):
            w, s, r = eviction()
            if mut == "rank":
                r[0][-2]["copy"]["rank"] = 1
            if mut == "duplicate":
                r[1].insert(-1, copy.deepcopy(r[1][-2]))
            if mut == "missing_shard":
                r[1].pop(-2)
            if mut == "resident":
                s[0]["profile"]["kv_mode"] = "resident"
            if mut == "foreign":
                r[1][-2]["copy"]["request_id"] = "other"
            if mut == "wrong_bytes":
                r[1][-2]["copy"]["bytes"] += 1
            with self.subTest(mut=mut), self.assertRaises(ValueError):
                merge(w, s, r)

    def test_cluster_eviction_plan_installs_real_connector_on_both_ranks(self):
        p = subprocess.run(
            [
                sys.executable,
                "-m",
                "uni3sim_pro",
                "tp2",
                "plan",
                "--target",
                "h100-sxm-80gb",
                "--kv",
                "cpu-offload",
                "--require-copy",
                "H2D",
                "--require-copy",
                "D2H",
            ],
            capture_output=True,
            text=True,
        )
        self.assertEqual(p.returncode, 0, p.stderr)
        for arm in json.loads(p.stdout)["launch"].values():
            argv = arm["server_argv"]
            self.assertEqual(argv[argv.index("--tensor-parallel-size") + 1], "2")
            self.assertEqual(
                json.loads(argv[argv.index("--kv-transfer-config") + 1])["kv_connector"],
                "OffloadingConnector",
            )
