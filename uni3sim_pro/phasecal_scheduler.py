"""vLLM scheduler types loaded only in an observed TP8 phase-calibration job."""

from vllm.v1.core.sched.scheduler import Scheduler

from .ds41_scheduler import DS41TraceScheduler
from .dspark_scheduler import DSparkTraceScheduler
from .phasecal_timing import NativeUpdateBoundary, SchedulerTimingMixin


class _MeasuredNative(NativeUpdateBoundary, Scheduler):
    """Keep existing observer I/O outside the native update timing interval."""


class TimedTargetScheduler(SchedulerTimingMixin, DS41TraceScheduler, _MeasuredNative):
    pass


class TimedDSparkScheduler(SchedulerTimingMixin, DSparkTraceScheduler, _MeasuredNative):
    pass
