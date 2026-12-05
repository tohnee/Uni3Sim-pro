"""Synthetic worker observations for checking the HTTP journal flow without weights."""

from types import SimpleNamespace

from tests.test_qwen4_observe import QSA, Indexer, Router, Tensor, blocks
from uni3sim_pro.qwen4_observe import install_qwen


def prepare_observations(enabled):
    idx = {i: Indexer() for i in QSA}
    routers = [Router() for _ in range(40)]
    modules = [(f"layers.{i}.self_attn.indexer", x) for i, x in idx.items()]
    modules.extend(
        (f"layers.{i}.mlp.experts", SimpleNamespace(router=x))
        for i, x in enumerate(routers)
    )
    h = (
        install_qwen(SimpleNamespace(named_modules=lambda: modules))
        if enabled
        else None
    )

    def execute(members):
        pos = [
            p for m in members for p in range(m["before"], m["before"] + m["scheduled"])
        ]
        if h is not None:
            h.begin()
        for idxr in idx.values():
            tensor = Tensor(
                [blocks(*range(max(0, (p + 1) // 4 - 512), (p + 1) // 4)) for p in pos]
            )
            positions = Tensor(pos)
            if h is not None:
                idxr.call(tensor, positions)
        for layer, router in enumerate(routers):
            ids = Tensor([[(p + layer + j) % 256 for j in range(8)] for p in pos])
            if h is not None:
                router.capture_fn(ids)
        if h is not None:
            return h.finish(members)["observations"]
        return None

    return execute


def make_observations(members):
    return prepare_observations(True)(members)
