import subprocess
import sys
import unittest
from copy import deepcopy
from importlib.util import find_spec
from types import SimpleNamespace

MODEL = "zai-org/GLM-5.3-Flash"
REV = "46a050bec13002ad29ee795c16e61cf4fa3c4a9c"


class GLMCaptureTests(unittest.TestCase):
    def test_text_server_receives_glm_alias_and_accepts_its_vocab(self):
        from unittest.mock import patch

        from uni3sim_pro.vllm_client import check_plan, collect_workload

        plan = {
            "requests": [
                {"id": "a", "at_ns": 0, "prompt_ids": [154820], "output_tokens": 2}
            ]
        }
        with self.assertRaises(ValueError):
            check_plan(plan, 2048)
        import inspect

        self.assertIn("model", inspect.signature(collect_workload).parameters)
        check_plan(plan, 2048, vocab_size=156160)
        with patch("uni3sim_pro.vllm_client.request_one", return_value={}) as send:
            collect_workload(8000, plan, "run", model=MODEL)
        self.assertEqual(send.call_args.kwargs["model"], MODEL)

    def api(self):
        self.assertIsNotNone(
            find_spec("uni3sim_pro.glm_capture"), "missing GLM trace capture"
        )
        from uni3sim_pro import glm_capture

        return glm_capture

    def test_cli_dispatch(self):
        p = subprocess.run(
            [sys.executable, "-m", "uni3sim_pro", "glm", "--help"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertIn("replay", p.stdout)
        self.assertIn("smoke", p.stdout)

    def test_read_scheduler_positions_from_new_and_cached_rows(self):
        api = self.api()
        out = SimpleNamespace(
            num_scheduled_tokens={"a": 5, "b": 1},
            scheduled_spec_decode_tokens={},
            preempted_req_ids=None,
            scheduled_new_reqs=[SimpleNamespace(req_id="a", num_computed_tokens=0)],
            scheduled_cached_reqs=SimpleNamespace(
                req_ids=["b"], num_computed_tokens=[8], resumed_req_ids=set()
            ),
        )
        self.assertEqual(
            api.members(out),
            [
                {"id": "a", "before": 0, "scheduled": 5},
                {"id": "b", "before": 8, "scheduled": 1},
            ],
        )
        # vLLM 0.34 reports preemptions on SchedulerOutput. CachedRequestData
        # no longer carries the earlier resumed_req_ids collection.
        del out.scheduled_cached_reqs.resumed_req_ids
        self.assertEqual(api.members(out)[1]["before"], 8)
        out.scheduled_spec_decode_tokens = {"a": [2]}
        with self.assertRaises(ValueError):
            api.members(out)

    def sample(self):
        w = {
            "schema": 1,
            "model": MODEL,
            "revision": REV,
            "modality": "text",
            "speculative_tokens": 0,
            "source_kind": "external_workload",
            "requests": [
                {"id": "a", "at_ns": 0, "prompt_ids": [1, 5], "output_ids": [7, 8]}
            ],
        }
        cap = {"workload": w, "world_size": 4, "engine_ids": {"a": "cmpl-glm-p-a-0"}}
        meta = {"kind": "meta", "model": MODEL, "revision": REV, "world_size": 4}

        def step(id, before, n):
            return {
                "kind": "batch",
                "members": [{"id": id, "before": before, "scheduled": n}],
            }

        steps = [
            step("unrelated", 0, 1),
            step("cmpl-glm-p-a-0-a1b2c3d4", 0, 2),
            step("cmpl-glm-p-a-0-a1b2c3d4", 2, 1),
        ]
        return cap, [meta, *steps]

    def test_join_checks_progress_and_world_and_refuses_cobatch(self):
        api = self.api()
        cap, rows = self.sample()
        trace = api.join(cap, rows)
        self.assertEqual(
            trace["steps"][0]["members"], [{"id": "a", "before": 0, "scheduled": 2}]
        )
        self.assertEqual(trace["source_kind"], "external_schedule")
        self.assertEqual(trace["requests"][0]["output_ids"], [7, 8])
        for corrupted in (rows[:-1], [dict(rows[0], world_size=8), *rows[1:]]):
            with self.assertRaises(ValueError):
                api.join(cap, corrupted)
        mixed = deepcopy(rows)
        mixed[-1]["members"].extend(mixed[1]["members"])
        with self.assertRaises(ValueError):
            api.join(cap, mixed)

    def test_client_exports_actual_token_ids_and_arrival_offsets(self):
        api = self.api()
        row = {
            "id": "cmpl-uniq-a-0",
            "chunks": [[112, [7, 8]], [115, [9]]],
            "output_tokens": 3,
            "prompt_tokens": 2,
            "prompt_ids": [1, 5],
            "issue_ns": 110,
            "scheduled_ns": 108,
            "complete_ns": 119,
            "first_choice_ns": 111,
            "last_choice_ns": 116,
        }
        cap = api.client_report(
            {"requests": [row], "window_start_ns": 100, "window_end_ns": 120},
            {
                "requests": [
                    {"id": "a", "at_ns": 8, "prompt_ids": [1, 5], "output_tokens": 3}
                ]
            },
            4,
        )
        self.assertEqual(
            cap["workload"]["requests"],
            [
                {
                    "id": "a",
                    "at_ns": 10,
                    "scheduled_at_ns": 8,
                    "prompt_ids": [1, 5],
                    "output_ids": [7, 8, 9],
                }
            ],
        )
        self.assertEqual(cap["engine_ids"], {"a": "cmpl-uniq-a-0"})
        self.assertEqual(
            cap["client_trace"]["requests"][0]["chunks"], [[112, 2], [115, 1]]
        )
        self.assertEqual(cap["scores"]["inferencex"]["output_tokens"], 3)
