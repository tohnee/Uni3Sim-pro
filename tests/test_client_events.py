import unittest
from tests.test_metrics import trace
from uni3sim_pro.metrics import score


class ClientEventsTests(unittest.TestCase):
    def test_sse_choices_and_loadgen_callbacks_can_have_different_timestamps(self):
        d=trace()
        a=d["requests"][0]
        a.update(infx_first_choice_ns=220,infx_last_choice_ns=850,loadgen_first_token_ns=250)
        inf=score(d,"inferencex")["per_request"][0]
        native=score(d,"mlperf-server")["per_request"][0]
        self.assertEqual((inf["ttft_ns"],inf["tpot_ns"]),(80,210))
        self.assertEqual((native["ttft_ns"],native["tpot_ns"]),(150,216))

    def test_offline_accepts_samplecomplete_count_without_first_token_callback(self):
        d=trace()
        for r in d["requests"]:
            r.update(scheduled_ns=100,issue_ns=100,chunks=[],chunk_coverage="partial",reported_output_tokens=4)
        self.assertEqual(score(d,"mlperf-offline")["output_tok_s"],10000000)
        with self.assertRaises(ValueError): score(d,"mlperf-server")

    def test_firsttokencomplete_and_final_count_suffice_for_server(self):
        d=trace()
        d["requests"][0].update(chunks=[],chunk_coverage="partial",reported_output_tokens=4,loadgen_first_token_ns=250)
        self.assertEqual(score(d,"mlperf-server")["per_request"][0]["tpot_ns"],216)

    def test_empty_inferencex_percentile_sentinel_is_separate_from_sample_availability(self):
        d=trace()
        for r in d["requests"]:
            r["chunks"]=r["chunks"][:1]
        result=score(d,"inferencex")
        self.assertEqual(result["p90_tpot_ns"],0)
        self.assertIsNone(result["p90_interactivity_tok_s"])
        self.assertEqual(result["tpot_sample_count"],0)

    def test_disagreed_token_count_and_illegal_callback_clock_are_rejected(self):
        for patch in ({"reported_output_tokens":5},{"loadgen_first_token_ns":50}):
            d=trace()
            d["requests"][0].update(patch)
            with self.assertRaises(ValueError): score(d,"mlperf-server")
