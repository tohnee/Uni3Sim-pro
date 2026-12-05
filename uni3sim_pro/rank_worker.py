"""vLLM entry point loaded only in the observed text service."""

from vllm.v1.worker.gpu_worker import Worker

from .rank_capture import RankWorkerMixin


class RankWorker(RankWorkerMixin, Worker):
    pass
