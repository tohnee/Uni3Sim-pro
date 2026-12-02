"""Pinned Linux vLLM 0.11.0 entry points loaded independently in engine core and MP workers."""

import importlib.metadata
import json
import os
from hashlib import sha256
from pathlib import Path
from time import monotonic_ns

import torch
import vllm
from vllm.distributed import get_tp_group
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.worker.gpu_worker import Worker

from scripts.measure_collectives import nccl_settings

from .calibration import MODEL, REVISION, ROOT, VERSION
from .calibration_cli import boot_clock
from .tp2_hooks import RankTimer, SchedulerJournal, allocator_geometry
from .vllm_hooks import verify_sources


def writer(name, meta):
    package = Path(vllm.__file__).parent
    verify_sources(package, importlib.metadata.version("vllm"))
    lock = json.loads((ROOT / "config/vllm-tp2-source-lock.json").read_text())
    for rel, expected in lock.items():
        if sha256((package / rel).read_bytes()).hexdigest() != expected:
            raise ValueError("TP2 communicator or worker source differs from lock: " + rel)
    run_dir = Path(os.environ["UNI3SIM_CAPTURE_JOURNAL"]).parent
    stream = (run_dir / (name + ".jsonl")).open("x", encoding="utf-8", buffering=1)
    identity = dict(run_id=os.environ["UNI3SIM_CAPTURE_ID"], clock_id=boot_clock())

    def emit(row):
        if row["kind"] in ("meta", "sealed"):
            row = dict(row, **identity)
        stream.write(json.dumps(row, separators=(",", ":")) + "\n")
        if row["kind"] == "sealed":
            stream.close()

    emit(dict(kind="meta", source_kind="vllm_cuda", **meta))
    return emit


class TP2Scheduler(Scheduler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        conf = self.vllm_config
        parallel = conf.parallel_config
        arm = "off" if parallel.disable_custom_all_reduce else "on"
        machine = json.loads(os.environ["UNI3SIM_TP2_MACHINE"])
        offload = conf.kv_transfer_config is not None
        if (
            parallel.tensor_parallel_size != 2
            or parallel.pipeline_parallel_size != 1
            or parallel.distributed_executor_backend != "mp"
            or self.scheduler_config.async_scheduling
            or not conf.model_config.enforce_eager
            or (offload and conf.kv_transfer_config.kv_connector != "OffloadingConnector")
            or bool(self.cache_config.enable_prefix_caching) != offload
            or (conf.model_config.model, conf.model_config.revision, str(conf.model_config.dtype))
            != (MODEL, REVISION, "torch.bfloat16")
            or arm != os.environ["UNI3SIM_TP2_ARM"]
        ):
            raise ValueError("unsupported TP2 engine configuration")
        profile = dict(
            model=MODEL,
            revision=REVISION,
            vllm=VERSION,
            dtype="bfloat16",
            tensor_parallel=2,
            custom_all_reduce=arm,
            kv_mode="cpu-offload" if offload else "resident",
            target=machine["target"],
            attention=os.environ["VLLM_ATTENTION_BACKEND"],
            max_seqs=self.scheduler_config.max_num_seqs,
            max_batched_tokens=self.scheduler_config.max_num_batched_tokens,
            max_model_len=self.scheduler_config.max_model_len,
            kv_blocks=self.kv_cache_config.num_blocks,
            block_size=self.cache_config.block_size,
            prefix_caching=offload,
            **{
                k: machine[k]
                for k in (
                    "torch",
                    "cuda",
                    "nccl",
                    "driver",
                    "topology",
                    "nccl_env",
                    "peer_access",
                    "architecture",
                )
            },
        )
        self.tp2 = SchedulerJournal(
            os.environ["UNI3SIM_CAPTURE_ID"], writer("scheduler", dict(profile=profile)),drain_on_marker_decode=offload
        )

    def schedule(self):
        start = monotonic_ns()
        output = super().schedule()
        self.tp2.begin(output, start)
        return output

    def update_from_output(self, scheduler_output, model_runner_output):
        results = super().update_from_output(scheduler_output, model_runner_output)
        self.tp2.finish(scheduler_output, results, monotonic_ns())
        return results


class TP2Worker(Worker):
    def execute_model(self, scheduler_output):
        if not hasattr(self, "tp2") and scheduler_output.total_num_scheduled_tokens:
            group = get_tp_group()
            if (
                group.world_size != 2
                or group.rank_in_group != self.rank
                or torch.cuda.current_device() != self.local_rank
            ):
                raise ValueError("TP communicator, local rank or CUDA device mismatch")
            props = torch.cuda.get_device_properties(self.local_rank)
            device = dict(
                rank=self.rank,
                device=self.local_rank,
                name=props.name,
                uuid=str(props.uuid),
                memory_bytes=props.total_memory,
            )
            machine = json.loads(os.environ["UNI3SIM_TP2_MACHINE"])
            if device != machine["devices"][self.rank] or machine["host_boot_id"] != boot_clock():
                raise ValueError("worker differs from preflight")
            attention = sorted({g.backend.get_name() for gs in self.model_runner.attn_groups for g in gs})
            emit = writer(
                "rank-" + str(self.rank),
                dict(
                    device=device,
                    attention=attention,
                    allocator=allocator_geometry(self.model_runner.kv_cache_config),
                    effective_nccl_env=nccl_settings(os.environ),
                ),
            )
            self.tp2 = RankTimer(torch.cuda, emit)
            self.tp2.install(group.device_communicator, torch.distributed)
            if self.vllm_config.kv_transfer_config is not None:
                from vllm import _custom_ops as ops
                from vllm.distributed.kv_transfer.kv_connector.v1.offloading_connector import OffloadingConnectorWorker
                from vllm.v1.kv_offload.worker.cpu_gpu import CpuGpuOffloadingHandler
                from .vllm_hooks import Recorder, install_copy_hooks
                def write_copy(row):
                    emit(dict(kind="copy",copy=dict(row["copy"],rank=self.rank)))
                timer=self.tp2
                timer.dma=Recorder(torch.cuda,write_copy,anchor=timer.anchor)
                prefix="cmpl-"+os.environ["UNI3SIM_CAPTURE_ID"]+"-"
                install_copy_hooks(timer.dma,OffloadingConnectorWorker,CpuGpuOffloadingHandler,ops,
                                   lambda req: not timer.sealed and req.startswith(prefix))
        if not hasattr(self, "tp2"):
            return super().execute_model(scheduler_output)
        return self.tp2.run(scheduler_output, super().execute_model)
