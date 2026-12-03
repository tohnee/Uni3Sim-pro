"""Native synchronous vLLM 0.34 observer for 1017 full-block DSpark calibration."""

import atexit
import json
import os
from pathlib import Path

from vllm.v1.core.sched.scheduler import Scheduler

from .ds41_model import MODEL, REVISION
from .dspark_observer import capture_before, finish_batch


class DSparkTraceScheduler(Scheduler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        cfg = self.vllm_config
        spec = cfg.speculative_config
        tp = cfg.parallel_config.tensor_parallel_size
        if (
            tp not in (4, 8)
            or cfg.parallel_config.pipeline_parallel_size != 1
            or cfg.parallel_config.data_parallel_size != 1
            or cfg.scheduler_config.async_scheduling
            or cfg.cache_config.enable_prefix_caching
            or spec is None
            or spec.method != "dspark"
            or spec.enable_adaptive_verification
            or spec.rejection_sample_method != "block"
            or spec.draft_sample_method != "probabilistic"
            or self.num_sampled_tokens_per_step != 1
            or "DeepseekV41ForCausalLM" not in cfg.model_config.hf_config.architectures
        ):
            raise ValueError(
                "expected synchronous TP4/8 DeepSeek 1017 DSpark with full-block verification"
            )
        self._drafts = {}
        path = Path(os.environ["UNI3SIM_DS41_JOURNAL"])
        self._journal = path.open("x", buffering=1)
        atexit.register(self._journal.close)
        self._raw = path.with_suffix(".drafts.jsonl").open("x", buffering=1)
        atexit.register(self._raw.close)
        self._seq = 0
        meta = {
            "kind": "meta",
            "model": MODEL,
            "revision": REVISION,
            "world_size": tp,
            "dspark_k": spec.num_speculative_tokens,
            "source_kind": "vllm_scheduler",
            "session_id": os.environ["UNI3SIM_DS41_SESSION_ID"],
        }
        self._write(self._journal, meta)
        self._write(self._raw, meta)

    @staticmethod
    def _write(stream, obj):
        stream.write(json.dumps(obj, separators=(",", ":")) + "\n")

    def update_draft_token_ids(self, draft_token_ids):
        # Includes draft rows produced for requests which stopped in the previous
        # target step. Those never enter a subsequent verification batch.
        for key, ids in zip(
            draft_token_ids.req_ids, draft_token_ids.draft_token_ids, strict=True
        ):
            req = self.requests.get(key)
            if req is None or req.is_finished():
                disposition = "terminal"
            elif req.is_prefill_chunk:
                disposition = "partial_prefill"
            else:
                disposition = "next_verify"
            self._write(
                self._raw,
                {
                    "kind": "draft",
                    "after_batch": self._seq,
                    "id": key,
                    "drafted_ids": list(ids),
                    "disposition": disposition,
                    "eligible_for_next_verify": disposition == "next_verify",
                },
            )
            if disposition == "next_verify":
                self._drafts[key] = list(ids)
        return super().update_draft_token_ids(draft_token_ids)

    def update_from_output(self, scheduler_output, model_runner_output):
        saved = capture_before(
            scheduler_output, model_runner_output, self.requests, self._drafts
        )
        result = super().update_from_output(scheduler_output, model_runner_output)
        if saved:
            self._seq += 1
            self._write(self._journal, finish_batch(saved))
        return result
