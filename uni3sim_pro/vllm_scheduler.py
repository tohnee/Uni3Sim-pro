"""vLLM --scheduler-cls entry point. This module runs only in the CUDA environment."""

import importlib.metadata
import json
import os
from pathlib import Path
import subprocess

import torch
import vllm
from vllm import _custom_ops
from vllm.distributed.kv_transfer.kv_connector.v1.offloading_connector import OffloadingConnectorWorker
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.kv_offload.worker.cpu_gpu import CpuGpuOffloadingHandler
from vllm.v1.worker.gpu_model_runner import GPUModelRunner

from .calibration import MODEL, REVISION, VERSION
from .vllm_hooks import ObservedScheduler, Recorder, install_worker_hooks, verify_sources


class CalibrationScheduler(ObservedScheduler, Scheduler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        verify_sources(Path(vllm.__file__).parent, importlib.metadata.version("vllm"))
        config = self.vllm_config
        if (
            torch.cuda.device_count() != 1
            or config.parallel_config.tensor_parallel_size != 1
            or config.parallel_config.pipeline_parallel_size != 1
            or self.scheduler_config.async_scheduling
            or not config.model_config.enforce_eager
            or str(config.model_config.dtype) != "torch.bfloat16"
            or config.model_config.revision != REVISION
            or config.model_config.model != MODEL
        ):
            raise ValueError(
                "expected single visible CUDA device, pinned BF16 Qwen3-4B and synchronous eager engine"
            )
        self.run_id = os.environ["UNI3SIM_CAPTURE_ID"]
        self.sealed = False
        journal = Path(os.environ["UNI3SIM_CAPTURE_JOURNAL"])
        self.stream = journal.open("x", encoding="utf-8", buffering=1)
        props = torch.cuda.get_device_properties(0)
        driver = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], text=True
        ).splitlines()[0]
        p = dict(
            model=MODEL,
            revision=REVISION,
            vllm=VERSION,
            dtype="bfloat16",
            gpu=props.name,
            device_uuid=str(getattr(props, "uuid", "unavailable")),
            device_memory_bytes=props.total_memory,
            torch=str(torch.__version__),
            cuda=str(torch.version.cuda),
            driver=driver.strip(),
            attention=os.environ["VLLM_ATTENTION_BACKEND"],
            kv_mode="cpu-offload" if config.kv_transfer_config else "resident",
            max_seqs=self.scheduler_config.max_num_seqs,
            max_batched_tokens=self.scheduler_config.max_num_batched_tokens,
            max_model_len=self.scheduler_config.max_model_len,
            kv_blocks=self.kv_cache_config.num_blocks,
            block_size=self.cache_config.block_size,
            prefix_caching=self.cache_config.enable_prefix_caching,
        )
        self.recorder = Recorder(torch.cuda, self.write_event, observe_attention=True)
        install_worker_hooks(
            self.recorder, GPUModelRunner, OffloadingConnectorWorker, CpuGpuOffloadingHandler, _custom_ops
        )
        self.write_event(
            dict(
                kind="meta",
                run_id=self.run_id,
                profile=p,
                clock_id=Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
            )
        )

    def write_event(self, event):
        self.stream.write(json.dumps(event, separators=(",", ":")) + "\n")
