import hashlib
import math
import unittest
from importlib.util import find_spec


def request(length, outputs=2):
    return {
        "id": "a",
        "prompt_ids": list(range(10, 10 + length)),
        "output_ids": [900] * outputs,
    }


class DeepSeekModelTests(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(
            find_spec("uni3sim_pro.ds41_model"), "missing DeepSeek 1017 shape model"
        )
        from uni3sim_pro import ds41_model

        self.m = ds41_model

    def work(self, r, start, n, **options):
        phase = "prefill" if start < len(r["prompt_ids"]) else "decode"
        gen = int(start + n >= len(r["prompt_ids"]))
        member = {
            "id": "a",
            "before": start,
            "scheduled": n,
            "phase": phase,
            "generated": gen,
        }
        return self.m.step_work([member], 4, requests={"a": r}, **options)

    def test_frozen_config_and_shared_owner_geometry(self):
        self.assertEqual(
            hashlib.sha256(self.m.CONFIG.read_bytes()).hexdigest(),
            "8be45ce0476004a3f529fd896115a4a2e800a129ad2d3ec05b16050f52e21879",
        )
        layers = self.m.layer_plan()
        self.assertEqual(len(layers), 40)
        self.assertEqual(layers[24], (1, 20, 24))
        self.assertEqual(layers[39], (1, 20, 36))
        self.assertEqual(layers[6], (2, 2, 2))
        self.assertEqual(layers[1], (0, None, None))
        for tp in (4, 8):
            pair = self.m.state_bytes([129, 3], tp)
            self.assertEqual(pair["compressed_kv"], (3 * (64 + 1) + 132) * 288)
            self.assertEqual(pair["index_keys"], (3 * (64 + 1) + 132) * 68)
            self.assertEqual(pair["swa"], (128 + 3) * 40 * 528)

    def test_reference_all_layers_bounded_decoder_uses_whole_prompt_suffix(self):
        r = request(140)
        a = self.work(r, 0, 11, prefill_policy="ced_bounded")
        b = self.work(r, 11, 129, prefill_policy="ced_bounded")
        whole = self.work(r, 0, 140, prefill_policy="ced_bounded")
        full = self.work(r, 0, 140)
        dec = self.work(r, 140, 1, prefill_policy="ced_bounded")
        self.assertEqual(a["phase"]["decoder_layer_tokens"], 0)
        self.assertEqual(b["phase"]["decoder_layer_tokens"], 20 * 128)
        self.assertEqual(whole["phase"]["encoder_layer_tokens"], 20 * 140)
        self.assertEqual(full["phase"]["decoder_layer_tokens"], 20 * 140)
        for field in (
            "decoder_boundary_kv_rows",
            "encoder_layer_tokens",
            "decoder_layer_tokens",
        ):
            self.assertEqual(
                a["phase"][field] + b["phase"][field], whole["phase"][field]
            )
        self.assertEqual(whole["phase"]["decoder_boundary_kv_rows"], 140)
        self.assertEqual(dec["phase"]["decoder_layer_tokens"], 20)
        self.assertEqual(dec["phase"]["decode_tokens"], 1)
        self.assertEqual(dec["routing"]["expert_assignments"], 240)
        self.assertGreater(
            full["flops_by_op"]["routed_moe"], whole["flops_by_op"]["routed_moe"]
        )

    def test_table_shards_and_cold_warm_host_traffic(self):
        cache = self.m.EngramCache(24)
        r = request(2)
        provided = {
            "a": {str(p): {str(l): [1] * 24 for l in (1, 14)} for p in range(3)}
        }
        cold = self.work(r, 0, 1, engram=provided, cache=cache)
        warm = self.work(r, 1, 1, engram=provided, cache=cache)
        local = self.work(r, 0, 1, engram=provided, placement="device")
        self.assertEqual(cold["bytes_by_op"]["engram_host"], 48 * 264)
        self.assertEqual(sum(cache.resident_bytes(4)), 48 * 264)
        self.assertEqual(warm["bytes_by_op"]["engram_host"], 0)
        self.assertEqual(warm["engram"]["hits"], 48)
        self.assertEqual(local["bytes_by_op"]["engram_host"], 0)
        self.assertEqual(local["bytes_by_op"]["engram_device"], 48 * 264)
        provided["a"]["0"]["1"] = [160000000] * 24
        with self.assertRaises(ValueError):
            self.work(r, 0, 1, engram=provided)

    def test_native_ngram_hash_is_stable_across_requests_and_chunking(self):
        rows = self.m.ngram_rows([10, 20, 30, 40], 3, 1)
        # Independent inference/engram.py forward from the pinned checkpoint.
        self.assertEqual(
            list(rows),
            [
                1326936,
                22120929,
                40011923,
                55142539,
                77849479,
                85421395,
                105208034,
                120570043,
                142088989,
                151706440,
                164511320,
                186980067,
                199834903,
                222266846,
                231919637,
                244765195,
                270969918,
                287524568,
                292261800,
                310632033,
                322879311,
                341250912,
                361620893,
                378628807,
            ],
        )
        self.assertEqual(len(set(rows)), 24)
        self.assertNotEqual(rows, self.m.ngram_rows([11, 20, 30, 40], 3, 1))
        self.assertEqual(rows, self.m.ngram_rows([55, 10, 20, 30, 40], 4, 1))
        self.assertNotEqual(rows, self.m.ngram_rows([10, 20, 30, 40], 3, 14))

    def test_provided_routes_control_working_set_and_real_gate_weights(self):
        r = request(2)
        routes = {
            "a": {str(p): {str(l): list(range(6)) for l in range(40)} for p in range(2)}
        }
        same = self.work(r, 0, 2, routes=routes)
        for l in range(40):
            routes["a"]["1"][str(l)] = list(range(6, 12))
        disjoint = self.work(r, 0, 2, routes=routes)
        self.assertEqual(
            disjoint["bytes_by_op"]["routed_expert_weights"],
            2 * same["bytes_by_op"]["routed_expert_weights"],
        )
        self.assertEqual(
            disjoint["flops_by_op"]["routed_moe"], same["flops_by_op"]["routed_moe"]
        )
        routes["a"]["1"]["3"] = [0] * 6
        with self.assertRaises(ValueError):
            self.work(r, 0, 2, routes=routes)
        logits = [0.0] * 384
        logits[1] = 3.0
        bias = [0.0] * 384
        bias[0] = 10.0
        ids, weights = self.m.router_topk(logits, bias)
        self.assertEqual(ids[:2], [0, 1])
        self.assertAlmostEqual(sum(weights), 1.5)
        self.assertAlmostEqual(
            weights[0] / weights[1], math.sqrt(math.log(2) / math.log1p(math.exp(3)))
        )

    def test_mixed_batch_phase_flops_explain_shared_step(self):
        a = request(140)
        b = dict(request(2), id="b")
        result = self.m.step_work(
            [
                {
                    "id": "a",
                    "before": 0,
                    "scheduled": 3,
                    "phase": "prefill",
                    "generated": 0,
                },
                {
                    "id": "b",
                    "before": 2,
                    "scheduled": 1,
                    "phase": "decode",
                    "generated": 1,
                },
            ],
            8,
            requests={"a": a, "b": b},
            prefill_policy="ced_bounded",
        )
        f = result["flops_by_phase"]
        self.assertEqual(f["prefill"]["lm_head"], 0)
        self.assertEqual(f["decode"]["lm_head"], 2 * 129280 * 5120)
        for op, value in result["flops_by_op"].items():
            self.assertEqual(value, f["prefill"][op] + f["decode"][op])
        self.assertEqual(result["csa2"]["window_rows_written"], 3 * 21 + 40)
        self.assertGreater(result["flops_by_op"]["mhc"], 0)

    def test_vllm_tp_head_partition_and_logical_host_cache_fill(self):
        cache = self.m.EngramCache(5)
        r = request(1)
        ledger = {"a": {"0": {}}}
        for l in (1, 14):
            primes, _, total = self.m.engram_bucket_layout(l)
            self.assertEqual(sum(primes), total)
            ledger["a"]["0"][str(l)] = [p - 1 for p in primes]
        d = self.work(r, 0, 1, engram=ledger, cache=cache)
        self.assertEqual(d["engram"]["host_bytes_by_rank"], [12 * 264] * 4)
        self.assertEqual(d["bytes_by_op"]["engram_cache_fill"], 48 * 264)
        self.assertEqual(d["engram"]["resident_bytes_by_rank"], [5 * 264] * 4)
