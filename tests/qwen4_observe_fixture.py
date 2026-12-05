"""Synthetic worker observations for checking the HTTP journal flow without weights."""

from types import SimpleNamespace

from tests.test_qwen4_observe import QSA, Indexer, Router, Tensor, blocks
from uni3sim_pro.qwen4_observe import install_qwen


def make_observations(members):
    idx = {i: Indexer() for i in QSA}
    routers = [Router() for _ in range(40)]
    modules = [(f"layers.{i}.self_attn.indexer", x) for i, x in idx.items()]
    modules.extend(
        (f"layers.{i}.mlp.experts", SimpleNamespace(router=x))
        for i, x in enumerate(routers)
    )
    h = install_qwen(SimpleNamespace(named_modules=lambda: modules))
    pos = [p for m in members for p in range(m["before"], m["before"] + m["scheduled"])]
    h.begin()
    for idxr in idx.values():
        idxr.call(
            Tensor(
                [blocks(*range(max(0, (p + 1) // 4 - 512), (p + 1) // 4)) for p in pos]
            ),
            Tensor(pos),
        )
    for layer, router in enumerate(routers):
        router.capture_fn(
            Tensor([[(p + layer + j) % 256 for j in range(8)] for p in pos])
        )
    return h.finish(members)["observations"]
