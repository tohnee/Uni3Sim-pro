"""Exercise the pinned vLLM first prefill selector with no cache hits/pressure."""

import ast
import hashlib
import os
import time
import unittest
from collections import deque
from pathlib import Path
from types import SimpleNamespace as NS

from tests.check_admission_sources import SHA
from uni3sim_pro.tp8_queue import snapshot

STATE = NS(PAUSED_ALL="PAUSED_ALL", UNPAUSED="UNPAUSED")
STATUS = NS(WAITING="WAITING", RUNNING="RUNNING", PREEMPTED="PREEMPTED")


def load(family):
    path = Path(os.environ["ADMISSION_SOURCE_DIR"]) / (family + ".py")
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != SHA[family]:
        raise ValueError("source digest differs")
    klass = next(
        n
        for n in ast.parse(raw).body
        if isinstance(n, ast.ClassDef) and n.name == "Scheduler"
    )
    names = (
        "schedule",
        "get_request_counts",
        "_next_waiting_queue",
        "_reserve_prefill_lookahead",
    )
    funcs = {
        n.name: n
        for n in klass.body
        if isinstance(n, ast.FunctionDef) and n.name in names
    }
    # Stop after selection, before constructing a worker payload.
    s = funcs["schedule"]
    i = next(
        i
        for i, n in enumerate(s.body)
        if isinstance(n, ast.Assert) and "total_num_scheduled_tokens" in ast.unparse(n)
    )
    s.body[i:] = ast.parse(
        "return num_scheduled_tokens, token_budget, input_budget, long_prefill_token_threshold"
    ).body
    tree = ast.Module(
        body=[*ast.parse("from __future__ import annotations").body, *funcs.values()],
        type_ignores=[],
    )
    scope = {"PauseState": STATE, "RequestStatus": STATUS, "time": time, "deque": deque}
    exec(compile(tree, str(path), "exec"), scope)  # noqa: S102
    return type("NativeSelector", (), {k: scope[k] for k in funcs})


class Queue(deque):
    def pop_request(self):
        return self.popleft()

    def peek_request(self):
        return self[0]

    def prepend_requests(self, items):
        self.extendleft(items)


class Prompt:
    priority = 0
    prefill_stats = None
    num_computed_tokens = 0
    status = "WAITING"
    num_stale_output_tokens = 0
    resumable = False
    has_encoder_inputs = False

    def __init__(self, name, n):
        self.request_id = name
        self.num_tokens = self.num_prompt_tokens = n


def noop(*a, **kw):
    return None


def allocate(*a, **kw):
    return object()


def engine(cls, budget, cap, threshold):
    s = cls()
    s.running = []
    s.waiting = Queue([Prompt("third", 14), Prompt("beta", 7)])
    s.kv_holding_waiting = Queue()
    s.async_kv_waiting = Queue()
    s.deferred_waiting = set()
    s.policy = "FCFS"
    s.max_num_scheduled_tokens = budget
    s.max_num_active_reqs = s.max_num_running_reqs = cap
    s.max_num_encoder_input_tokens = 0
    s.scheduler_config = NS(
        max_num_batched_tokens=budget,
        long_prefill_token_threshold=threshold,
        enable_chunked_prefill=True,
        max_async_kv_loads_per_step=None,
        max_num_inflight_kv_loads=None,
    )
    s.vllm_config = NS(speculative_config=None, profiler_config=NS(profiler=None))
    s.kv_cache_manager = NS(
        new_step_starts=noop, allocate_slots=allocate, get_blocks=allocate
    )
    s.cache_aware_window = False
    s.log_stats = False
    s.collect_stats = False
    s.current_step = 0
    s.kv_cache_manager.record_prefix_cache_stats = noop
    s.is_encoder_decoder = False
    s.scheduler_reserve_full_isl = False
    s.aux_output_connector = None
    s._ec_transfer_pending = noop
    s.prefix_replay_tokens = 0
    s._pause_state = "UNPAUSED"
    s.pp_microbatch_cap = None
    s.lora_config = None
    s.connector = None
    s.local_prefill_interval = 1
    s.need_mamba_block_aligned_split = False
    s.adaptive_long_prefill_threshold = False
    s.num_waiting_for_streaming_input = 0
    s.num_spec_tokens = s.num_prefill_lookahead = s.num_lookahead_tokens = 0
    s.can_skip_drafts = False
    s._handle_blocked_waiting_request = lambda _: True
    s._mark_prefix_replay = lambda *args: 0
    s._get_local_prefix_cache_hit = lambda *args: (None, 0, 0, False)
    s._unreserve_parked = s._set_kv_fetch_stage = noop
    s._parked_reservations = {}
    s._inflight_prefills = set()
    return s


class SourceTest(unittest.TestCase):
    def check(self, family):
        cls = load(family)
        for budget, cap, threshold, expected in (
            (256, 4, 0, [14, 7]),
            (16, 4, 0, [14, 2]),
            (256, 1, 0, [14]),
            (256, 4, 4, [4, 4]),
        ):
            s = engine(cls, budget, cap, threshold)
            q = snapshot(s)
            chosen, tokens_left, inputs_left, t = s.schedule()
            self.assertEqual(list(chosen.values()), expected)
            self.assertEqual(tokens_left, q["scheduled_limit"] - sum(expected))
            self.assertEqual(inputs_left, q["input_limit"] - sum(expected))
            self.assertEqual(t, q["effective_prefill_threshold"])

    def test_qwen4(self):
        self.check("qwen4")

    def test_ds41(self):
        self.check("ds41")
