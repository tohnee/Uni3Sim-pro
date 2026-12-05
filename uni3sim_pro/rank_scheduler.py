"""vLLM entry points for the diagnostic TP8 scheduler."""

from .ds41_scheduler import DS41TraceScheduler
from .qwen4_scheduler import Qwen4TraceScheduler
from .rank_launch import RankSchedulerMixin


class DS41RankScheduler(RankSchedulerMixin, DS41TraceScheduler):
    pass


class Qwen4RankScheduler(RankSchedulerMixin, Qwen4TraceScheduler):
    pass
