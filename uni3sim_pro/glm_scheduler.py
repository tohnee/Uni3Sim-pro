"""Optional vLLM V1 scheduler journal for the GLM text-only calibration launcher."""

import atexit
import json
import os
from pathlib import Path

from vllm.v1.core.sched.scheduler import Scheduler

from .glm_capture import MODEL, REVISION, members


class GLMTraceScheduler(Scheduler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        cfg = self.vllm_config
        tp = cfg.parallel_config.tensor_parallel_size
        if (
            tp not in (4, 8)
            or cfg.parallel_config.pipeline_parallel_size != 1
            or cfg.parallel_config.data_parallel_size != 1
            or cfg.speculative_config is not None
            or cfg.scheduler_config.async_scheduling
            or cfg.cache_config.enable_prefix_caching
            or "Glm5NextForConditionalGeneration"
            not in cfg.model_config.hf_config.architectures
        ):
            raise ValueError(
                "expected synchronous GLM text TP4/8 without speculation, prefix cache or DP"
            )
        # One line-buffered stream per engine process keeps per-step I/O bounded.
        path = Path(os.environ["UNI3SIM_GLM_JOURNAL"])
        self.glm_journal = path.open("x", buffering=1)
        atexit.register(self.glm_journal.close)
        self._glm_write(
            {"kind": "meta", "model": MODEL, "revision": REVISION, "world_size": tp}
        )

    def _glm_write(self, record):
        self.glm_journal.write(json.dumps(record, separators=(",", ":")) + "\n")

    def schedule(self, *args, **kwargs):
        result = super().schedule(*args, **kwargs)
        batch = members(result)
        if batch:
            self._glm_write({"kind": "batch", "members": batch})
        return result
