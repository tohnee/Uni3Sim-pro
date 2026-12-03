"""Opt-in vLLM 0.34 GPU worker that records stage-local CUDA events."""

from vllm.v1.worker.gpu_worker import Worker

from .phasecal_timing import WorkerTimingMixin


class PhaseWorker(WorkerTimingMixin, Worker):
    pass
