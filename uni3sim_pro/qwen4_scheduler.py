"""vLLM V1 batch observer for the non-speculative Qwen4 text service."""

import os

from . import qwen4_model
from .glm_scheduler import GLMTraceScheduler


class Qwen4TraceScheduler(GLMTraceScheduler):
    model = qwen4_model
    architecture = "Qwen4MoeForConditionalGeneration"
    journal_env = "UNI3SIM_QWEN4_JOURNAL"

    def _glm_write(self, record):
        if record["kind"] == "meta" and "UNI3SIM_QWEN4_SESSION_ID" in os.environ:
            record["session_id"] = os.environ["UNI3SIM_QWEN4_SESSION_ID"]
        super()._glm_write(record)
