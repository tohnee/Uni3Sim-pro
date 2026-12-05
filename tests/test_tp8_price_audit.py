import unittest

from uni3sim_pro.tp8_fit import message_fit

try:
    from uni3sim_pro.tp8_price_audit import audit_prices
except ModuleNotFoundError as exc:
    if exc.name != "uni3sim_pro.tp8_price_audit":
        raise
    audit_prices = None

AR = "all_reduce"
AG = "all_gather"
FULL = list(range(8))


def pred(kind=AR, size=4096, name="block.reduce"):
    return {
        "operation": {"kind": kind, "payload_bytes": size, "ranks": FULL},
        "name": name,
    }


def observed(kind=AR, size=4096, backend="pynccl", ns=20):
    return {
        "kind": kind,
        "payload_bytes": size,
        "ranks": FULL,
        "backend": backend,
        "start_ns": 30,
        "end_ns": 30 + ns,
        "api": "TestScope." + kind,
    }


def ranks(*events):
    return [
        {"rank": r, "batch_index": 3, "events": [dict(e) for e in events]}
        for r in range(8)
    ]


def indexed(result):
    return {(row["kind"], row["input_bytes"]): row for row in result["by_size"]}


class FunnelTest(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(audit_prices, "missing TP8 price audit interface")

    def test_type_size_and_multiplicity_failures_are_separate(self):
        graphs = [[pred(), pred(), pred(AG, 62080), pred(AR, 16)]]
        data = [ranks(observed(), observed(AG, 128))]
        result = audit_prices(graphs, data)
        self.assertEqual(result["total"]["funnel"]["expected_calls"], 4)
        self.assertEqual(result["total"]["funnel"]["size_present_on_all_ranks"], 2)
        self.assertEqual(result["total"]["funnel"]["equal_count"], 0)
        self.assertEqual(
            result["total"]["excluded_calls"], {"count_mismatch": 2, "size_absent": 2}
        )
        self.assertEqual(result["total"]["usable_group_samples"], 0)
        rows = indexed(result)
        first = rows[AR, 4096]["first_by_reason"]["count_mismatch"]
        self.assertEqual(first["batch_index"], 0)
        self.assertEqual(first["worker_batch_index"], 3)
        self.assertEqual(first["predicted_count"], 2)
        self.assertEqual(first["full_group_counts"], [1] * 8)
        self.assertEqual(rows[AG, 128]["unpredicted_rank_calls"], [1] * 8)
        self.assertEqual(rows[AG, 128]["unpredicted_batches"], 1)
        self.assertEqual(
            rows[AG, 62080]["first_by_reason"]["size_absent"][
                "observed_sizes_same_kind"
            ],
            [128],
        )
        self.assertEqual(rows[AG, 62080]["expected_example_names"], ["block.reduce"])

    def test_success_prices_match_max_over_ranks_then_ceil_median_over_group_samples(
        self,
    ):
        a = ranks(observed(ns=3), observed(ns=6), observed(AG, 65537, ns=50))
        a[7]["events"][0]["end_ns"] += 2
        result = audit_prices(
            [[pred(), pred(), pred(AG, 65537)]], [a], small_bytes=4096
        )
        groups = indexed(result)
        self.assertEqual(groups[AR, 4096]["price_ns"], 6)
        self.assertEqual(groups[AG, 65537]["price_ns"], 50)
        self.assertEqual(groups[AR, 4096]["full_group_rank_calls"], [2] * 8)
        self.assertEqual(result["total"]["usable_group_samples"], 3)
        self.assertEqual(result["small"]["usable_group_samples"], 2)
        self.assertEqual(result["by_kind"][AG]["small"]["expected_calls"], 0)
        self.assertEqual(result["small"]["excluded_calls"], {})

    def test_operation_absent_gather_is_not_allgather(self):
        result = audit_prices([[pred(AG, 128)]], [ranks(observed("gather", 128))])
        self.assertEqual(result["total"]["excluded_calls"], {"operation_absent": 1})
        self.assertEqual(result["other_observed_collectives"]["gather"], [1] * 8)

    def test_invalid_or_misordered_ranks_are_rejected(self):
        for batch in (ranks()[::-1], ranks()[:-1]):
            with self.assertRaises(ValueError):
                audit_prices([[pred()]], [batch])
        with self.assertRaises(ValueError):
            audit_prices([[pred()]], [], small_bytes=0)

    def test_missing_ranks_and_subgroup_calls_are_identified_separately(self):
        data = ranks(observed(), observed(AG))
        data[2]["events"].pop(0)
        data[4]["events"][1]["ranks"] = [0, 1, 2, 3]
        result = audit_prices([[pred(), pred(AG)]], [data])
        self.assertEqual(
            result["total"]["excluded_calls"],
            {"rank_absent": 1, "participant_mismatch": 1},
        )
        self.assertEqual(result["total"]["funnel"]["size_present_on_all_ranks"], 1)
        self.assertEqual(result["total"]["funnel"]["full_group_on_all_ranks"], 0)
        self.assertEqual(indexed(result)[AG, 4096]["partial_group_rank_calls"][4], 1)

    def test_one_failed_call_invalidates_all_others_only_for_that_size(self):
        result = audit_prices(
            [[pred(), pred(), pred(AG)], [pred()]],
            [
                ranks(observed(), observed(), observed(AG)),
                ranks(observed(), observed()),
            ],
        )
        r = indexed(result)[AR, 4096]
        self.assertEqual(
            r["excluded_calls"], {"count_mismatch": 1, "size_invalidated": 2}
        )
        self.assertEqual(r["funnel"]["positive_duration"], 2)
        self.assertEqual(r["usable_group_samples"], 0)
        self.assertEqual(result["total"]["usable_group_samples"], 1)
        self.assertEqual(indexed(result)[AG, 4096]["price_ns"], 20)

    def test_unknown_backend_across_rank_and_across_call_rejections_and_zero_time(self):
        ev = [pred(size=x) for x in (4, 8, 16, 32, 32, 64)]
        data = ranks(
            observed(size=4),
            observed(size=8),
            observed(size=16, ns=0),
            observed(size=32),
            observed(size=32, backend="custom"),
            observed(size=64, ns=0),
        )
        data[0]["events"][0]["backend"] = "unknown"
        data[6]["events"][1]["backend"] = "custom"
        data[7]["events"][-1]["end_ns"] += 1
        result = audit_prices([ev], [data])
        self.assertEqual(
            result["total"]["excluded_calls"],
            {
                "unknown_backend": 1,
                "backend_differs_by_rank": 1,
                "nonpositive_duration": 1,
                "backend_varies_for_size": 2,
            },
        )
        self.assertEqual(result["total"]["funnel"]["known_consistent_backend"], 4)
        self.assertEqual(result["total"]["funnel"]["positive_duration"], 3)
        self.assertEqual(result["total"]["funnel"]["usable_group_samples"], 1)
        self.assertEqual(indexed(result)[AR, 64]["price_ns"], 1)
        self.assertEqual(result["prices"], [{"kind": AR, "input_bytes": 64, "ns": 1}])

    def test_unpredicted_extra_batch_does_not_change_price(self):
        result = audit_prices(
            [[pred()], []],
            [ranks(observed(ns=10)), ranks(observed(ns=90, backend="unknown"))],
        )
        self.assertEqual(result["total"]["excluded_calls"], {})
        self.assertEqual(result["total"]["usable_group_samples"], 1)
        self.assertEqual(indexed(result)[AR, 4096]["unpredicted_rank_calls"], [1] * 8)
        self.assertEqual(
            result["prices"], [{"kind": AR, "input_bytes": 4096, "ns": 10}]
        )

    def test_differential_agreement_with_fitter_and_reason_conservation(self):
        from random import Random

        rng = Random(71)
        for _ in range(25):
            shapes = [(AR, 8), (AG, 65536), (AG, 65537), (AR, 31)]
            graphs = []
            records = []
            for i in range(4):
                keys = rng.choices(shapes, k=9)
                graphs.append([pred(*key) for key in keys])
                measurements = ranks(
                    *(observed(*key, ns=rng.randint(0, 6)) for key in keys)
                )
                row = rng.choice(measurements)
                rng.choice(row["events"])["backend"] = "unknown"
                if rng.randrange(4):
                    rng.choice(measurements)["events"].pop()
                records.append(measurements)
            spec, info = message_fit(graphs, records)
            result = audit_prices(graphs, records)
            self.assertEqual(result["prices"], spec["prices"])
            for key in ("expected_calls", "usable_group_samples"):
                self.assertEqual(result["total"][key], info[key])
            for row in result["by_size"]:
                self.assertEqual(
                    sum(row["excluded_calls"].values()) + row["usable_group_samples"],
                    row["funnel"]["expected_calls"],
                )
                vals = list(row["funnel"].values())
                self.assertEqual(vals, sorted(vals, reverse=True))

    def test_producer_family_and_dispatch_samples_remain_visible_after_rejection(self):
        graph = [
            pred(AR, 10240, "L00.attention_ar"),
            pred(AR, 10240, "L19.attention_ar"),
            pred(AR, 10240, "embedding_ar"),
        ]
        worker = ranks(
            dict(
                observed(AR, 10240),
                dtype="bfloat16",
                output_bytes=10240,
                input_shape=[5120],
            )
        )
        result = audit_prices([graph], [worker])
        row = indexed(result)[AR, 10240]
        self.assertEqual(
            row["reference_call_sites"], {"L*.attention_ar": 2, "embedding_ar": 1}
        )
        self.assertEqual(row["observed_backend_rank_samples"], {"pynccl": 8})
        self.assertEqual(row["observed_examples"][0]["input_shape"], [5120])
        self.assertEqual(row["observed_examples"][0]["output_bytes"], 10240)


class ArchiveTest(unittest.TestCase):
    def test_archive_cli_recomputes_original_failures_without_relaxing_policy(self):
        import json
        import subprocess
        import sys
        from pathlib import Path
        from tempfile import TemporaryDirectory

        with TemporaryDirectory() as td:
            out = Path(td) / "audit.json"
            run = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "uni3sim_pro.tp8_price_audit",
                    "archive",
                    "evidence/tp8-calibration",
                    "--out",
                    str(out),
                ],
                capture_output=True,
                check=False,
            )
            self.assertEqual(run.returncode, 0, run.stderr.decode())
            self.assertTrue(out.is_file())
            result = json.loads(out.read_text())
            for family, exp in [
                ("ds41", (752, 671, 567, 104)),
                ("qwen4", (664, 664, 656, 8)),
            ]:
                for arm in ("allowed", "disabled"):
                    a = result[family][arm]
                    self.assertFalse(a["hardware_run_performed"])
                    self.assertEqual(a["total"]["expected_calls"], exp[0])
                    self.assertEqual(a["small"]["expected_calls"], exp[1])
                    self.assertEqual(
                        a["small"]["excluded_calls"],
                        {"count_mismatch": exp[2], "size_absent": exp[3]},
                    )
                    self.assertEqual(a["total"]["usable_group_samples"], 0)
                    self.assertEqual(a["batch_count"], 8)
                    self.assertEqual(a["frozen_price_check"], "equal")

    def test_archive_rejects_tampered_checksum(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory

        from uni3sim_pro.tp8_price_audit import archive

        with TemporaryDirectory() as tmp:
            p = Path(tmp) / "ds41"
            p.mkdir()
            (p / "raw.zip").write_bytes(b"tampered")
            (p / "raw.zip.sha256").write_text("deadbeef  raw.zip\n")
            with self.assertRaisesRegex(ValueError, "checksum"):
                archive(tmp)
