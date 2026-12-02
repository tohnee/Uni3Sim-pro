"""vLLM V1 batch observer for the non-speculative 1017 text service."""

import os

from . import ds41_model
from .glm_scheduler import GLMTraceScheduler


class DS41TraceScheduler(GLMTraceScheduler):
    model = ds41_model
    architecture = "DeepseekV41ForCausalLM"
    journal_env = "UNI3SIM_DS41_JOURNAL"

    def _glm_write(self, record):
        if record["kind"] == "meta" and "UNI3SIM_DS41_SESSION_ID" in os.environ:
            record["session_id"] = os.environ["UNI3SIM_DS41_SESSION_ID"]
        super()._glm_write(record)
