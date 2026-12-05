"""State, message, and logical traffic checks for DeepSeek 1017, TP4/8."""

import unittest
from inspect import signature

from uni3sim_pro import ds41_cli, ds41_model


def members(data, before, width):
    request = data["requests"][0]
    return [{"id": request["id"], "before": before, "scheduled": width}]


class LayerWorkTests(unittest.TestCase):
    def test_layer_work_conserves_shared_weights_and_paired_compressor_rows(self):
        self.assertIn("layer_detail", signature(ds41_model.step_work).parameters)
        samples = [
            ("reference", 7, 0, 1),
            ("reference", 7, 1, 6),
            ("reference", 7, 7, 1),
            ("ced_bounded", 142, 0, 3),
            ("ced_bounded", 142, 12, 5),
        ]
        for policy, prompt, before, width in samples:
            with self.subTest(policy=policy, before=before):
                req = {"a": {"prompt_ids": [61] * prompt, "output_ids": [70, 72]}}
                batch = [{"id": "a", "before": before, "scheduled": width}]
                opts = {"requests": req, "prefill_policy": policy}
                legacy = ds41_model.step_work(batch, 8, **opts)
                detail = ds41_model.step_work(batch, 8, layer_detail=True, **opts)
                layers = detail.pop("_layers")
                self.assertEqual(legacy, detail)
                self.assertEqual(
                    layers[2]["stats"]["owner_rows_written"],
                    (before + width) // 2 - before // 2,
                )
                self.assertEqual(layers[3]["stats"]["owner_rows_written"], 0)
                for key, exclude in [
                    ("flops_by_op", {"lm_head"}),
                    (
                        "bytes_by_op",
                        {"token_embedding", "lm_head_weights", "tp_collective"},
                    ),
                ]:
                    for name, value in detail[key].items():
                        if name not in exclude:
                            self.assertEqual(
                                sum(row[key][name] for row in layers), value, name
                            )

    def test_per_token_per_layer_reads_capture_hashes_and_rank_local_hits(self):
        self.assertIn("layer_detail", signature(ds41_model.step_work).parameters)
        data = ds41_cli.smoke_input()
        requests = {r["id"]: r for r in data["requests"]}
        for tp in (4, 8):
            detail = ds41_model.step_work(
                members(data, 0, 8),
                tp,
                requests=requests,
                layer_detail=True,
                cache=ds41_model.EngramCache(256),
            )
            for layer in (1, 14):
                reads = detail["_layers"][layer]["reads"]
                self.assertEqual(len(reads), 8 * tp)
                position = [r for r in reads if r["position"] == 3]
                ids = [x for row in position for x in row["row_ids"]]
                self.assertEqual(
                    ids, ds41_model.ngram_rows(requests["long"]["prompt_ids"], 3, layer)
                )
                self.assertEqual(sorted(r["rank"] for r in position), list(range(tp)))
                self.assertTrue(all(len(r["row_ids"]) == 24 // tp for r in reads))
                self.assertTrue(
                    all(not r["host_rows"] for r in reads if r["position"] == 7)
                )


class DeepSeekTimelineTests(unittest.TestCase):
    def trace(self, tp, chunks, prompt=8, policy="reference", placement="host"):
        import importlib.util

        from uni3sim_pro.state_timeline import StateTimeline

        self.assertIsNotNone(importlib.util.find_spec("uni3sim_pro.ds41_graph"))
        from uni3sim_pro.ds41_graph import populate

        tracker = StateTimeline(tp, ds41_cli.RATES)
        requests = {"a": {"prompt_ids": [61] * prompt, "output_ids": [62, 63]}}
        before, merged = 0, []
        for width in chunks:
            members = [{"id": "a", "before": before, "scheduled": width}]
            work = ds41_model.step_work(
                members,
                tp,
                requests=requests,
                prefill_policy=policy,
                placement=placement,
                layer_detail=True,
            )
            graph = tracker.new_step()
            populate(
                graph, members, work, tp=tp, requests=requests, prefill_policy=policy
            )
            self.assertNotIn("_layers", work)
            trace = graph.finish()
            traffic = work["bytes_by_op"]
            self.assertEqual(
                trace["totals"],
                {
                    "flops": sum(work["flops_by_op"].values()),
                    "hbm_bytes": sum(traffic.values())
                    - traffic["tp_collective"]
                    - traffic["engram_host"],
                    "host_bytes": traffic["engram_host"],
                    "logical_tx_bytes": traffic["tp_collective"],
                },
            )
            merged.append({e["name"]: e for e in trace["events"]})
            before += width
        return merged

    def test_consumer_reads_last_completed_owner_rows_across_chunks(self):
        a, b, c = self.trace(8, [2, 1, 1])
        old = ["a", "csa2_kv", 2, -1, 1]
        self.assertIn(old, a["L02.publish"]["writes"])
        self.assertIn(old, b["L03.attention"]["reads"])
        self.assertIn(a["L02.publish"]["id"], b["L03.attention"]["after"])
        self.assertIn(["a", "csa2_selection", 2, -1, 3], b["L03.attention"]["reads"])
        self.assertIn(["a", "compressor_tail", 2, -1, 3], c["L02.publish"]["reads"])
        self.assertIn(["a", "csa2_kv", 2, -1, 2], c["L03.attention"]["reads"])
        self.assertIn(["a", "candidate_blocks", 20, -1, 4], c["L24.index"]["reads"])

    def test_engram_host_issue_join_and_separate_gathers(self):
        for tp in (4, 8):
            (trace,) = self.trace(tp, [8])
            for layer in ("L01.", "L14."):
                prefetch, demand = (
                    trace[layer + "engram_prefetch"],
                    trace[layer + "engram_rows"],
                )
                self.assertIn(prefetch["id"], demand["after"])
                self.assertEqual(
                    prefetch["meta"]["bytes_by_rank"], [8 * (24 // tp) * 264] * tp
                )
                self.assertEqual(len(prefetch["meta"]["rank_reads"]), tp * 8)
                heads = trace[layer + "engram_heads_ag"]
                self.assertEqual(
                    heads["operation"]["payload_bytes"], 8 * 24 * 256 * 2 // tp
                )
                self.assertIn(demand["id"], heads["after"])
                self.assertIn(layer + "engram_wkv_ag", trace)
            self.assertEqual(
                sum(
                    e["operation"]["kind"] == "all_gather"
                    for e in trace.values()
                    if e["operation"]
                ),
                5,
            )
            self.assertEqual(
                trace["L01.engram_prefetch"]["start_ns"],
                trace["embedding_ar"]["end_ns"],
            )

    def test_early_ced_only_produces_boundary_kv_and_then_consumers_start(self):
        a, b = self.trace(
            4, [13, 4], prompt=142, policy="ced_bounded", placement="device"
        )
        self.assertIn("L20.publish", a)
        self.assertNotIn("L20.attention", a)
        self.assertNotIn("L21.publish", a)
        self.assertIn(["a", "csa2_kv", 20, -1, 17], b["L21.attention"]["reads"])
        self.assertTrue(all(not e["host_bytes"] for e in a.values()))


class ReplayIntegrationTests(unittest.TestCase):
    def test_timeline_is_opt_in_and_the_same_adapter_prices_fixed_and_free(self):
        data = ds41_cli.smoke_input()
        self.assertIn("resource_timeline", signature(ds41_cli.simulate).parameters)
        for tp in (4, 8):
            result = ds41_cli.simulate(
                data, tp, resource_timeline=True, engram_cache_rows=1024
            )
            again = ds41_cli.simulate(
                data, tp, resource_timeline=True, engram_cache_rows=1024
            )
            self.assertEqual(again, result)
            self.assertFalse(result["hardware_run_performed"])
            self.assertEqual(result["timing_source"], "uncalibrated_resource_timeline")
            for branch in ("free", "fixed"):
                for step in result[branch]["steps"]:
                    timeline = step["resource_timeline"]
                    self.assertEqual(timeline["duration_ns"], step["cost_ns"])
                    self.assertEqual(
                        timeline["totals"]["host_bytes"],
                        step["work"]["bytes_by_op"]["engram_host"],
                    )
                    self.assertEqual(
                        timeline["totals"]["logical_tx_bytes"],
                        step["work"]["bytes_by_op"]["tp_collective"],
                    )
            legacy = ds41_cli.simulate(data, tp)
            self.assertNotIn("resource_timeline", legacy["fixed"]["steps"][0])

    def test_cli_exposes_resource_timeline_for_all_text_paths(self):
        import argparse

        parser = argparse.ArgumentParser()
        ds41_cli.configure(parser.add_subparsers())
        for command in [
            ["smoke"],
            ["replay", "--trace", "a"],
            ["predict", "--workload", "b"],
        ]:
            options, unknown = parser.parse_known_args(
                ["ds41", *command, "--out", "c", "--resource-timeline"]
            )
            self.assertNotIn("--resource-timeline", unknown)
            self.assertTrue(options.resource_timeline)
