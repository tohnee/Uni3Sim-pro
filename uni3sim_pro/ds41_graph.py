"""DeepSeek-1017 text path. Build a logical TP-group dependency graph from layer work."""

from .ds41_model import INDEX_ROW, KV_ROW, SWA_ROW, TABLE_ROW, layer_plan, text_config
from .fabric import Operation


def _ranges(members, requests, bounded):
    window = text_config()["sliding_window"]
    for m in members:
        tail = max(0, len(requests[m["id"]]["prompt_ids"]) - window) if bounded else 0
        yield m["id"], m["before"], m["before"] + m["scheduled"], tail


def _states(layer, ranges):
    """Model ordered interval publishes and one selection per active query interval.

    The keys name the logical replicated state (-1). Version of compressed keys
    counts *complete* rows, selection version is the exclusive query frontier.
    """
    ratio, owner, selector = layer_plan()[layer]
    boundary = text_config()["candidate_source_layer_id"]
    prev, published, index_in, selected, used, queries = [], [], [], [], [], []
    for rid, start, end, tail in ranges:
        first = max(start, tail) if layer >= boundary else start
        if layer > boundary and first >= end:
            continue
        swa = (rid, "swa", layer, -1, end)
        if start > (tail if layer > boundary else 0):
            prev.append((rid, "swa", layer, -1, start))
        published.append(swa)
        rows = end // ratio if ratio else 0
        if rows:
            kv = (rid, "csa2_kv", owner, -1, rows)
            idx = (rid, "csa2_index_key", owner, -1, rows)
            if layer == owner and rows > start // ratio:
                published.extend((kv, idx))
        if ratio > 1 and layer == owner:
            if start % ratio:
                prev.append((rid, "compressor_tail", layer, -1, start))
            published.append((rid, "compressor_tail", layer, -1, end))
        if first >= end:
            continue
        queries.append({"request": rid, "start": first, "end": end})
        used.append(swa)
        if rows:
            selection = (rid, "csa2_selection", selector, -1, end)
            used.extend((kv, selection))
            if layer == selector:
                candidate = (rid, "candidate_blocks", boundary, -1, end)
                index_in.append(idx)
                selected.append(selection)
                if layer == boundary:
                    selected.append(candidate)
                elif layer > boundary:
                    index_in.append(candidate)
    return prev, published, index_in, selected, used, queries


def _prefetch(graph, ranges, rows, tp, after):
    states = {}
    for layer, row in enumerate(rows):
        if not row["bytes_by_op"]["engram_host"]:
            continue
        by_rank = [0] * tp
        for access in row["reads"]:
            by_rank[access["rank"]] += len(access["host_rows"]) * TABLE_ROW
        misses = {
            (read["request"], read["rank"])
            for read in row["reads"]
            if read["host_rows"]
        }
        refs = [
            (rid, "engram_prefetch", layer, r, end)
            for rid, _, end, _ in ranges
            for r in range(tp)
            if (rid, r) in misses
        ]
        graph.add(
            f"L{layer:02d}.engram_prefetch",
            "host",
            after=after,
            host_bytes=sum(by_rank),
            writes=refs,
            meta={"bytes_by_rank": by_rank, "rank_reads": row["reads"]},
        )
        states[layer] = refs
    return states


def populate(graph, members, work, *, tp, requests, prefill_policy="reference"):
    c = text_config()
    h = c["hidden_size"]
    layers = work.pop("_layers")
    ranges = list(_ranges(members, requests, prefill_policy == "ced_bounded"))
    ranks = tuple(range(tp))
    last = ()
    prefix = ""
    work["tp_padding_tx_bytes"] = 0

    def add(name, resource="gpu", **kwargs):
        nonlocal last
        last = (graph.add(prefix + name, resource, after=last, **kwargs),)

    def ar(name, payload, **kw):
        padded = max(
            payload, tp
        )  # common ring injector requires at least one byte per slice
        extra = 2 * (tp - 1) * (padded - payload)
        work["tp_padding_tx_bytes"] += extra
        work["bytes_by_op"]["tp_collective"] += extra
        add(
            name,
            "fabric",
            operation=Operation("all_reduce", "ring", ranks, padded),
            meta={"unpadded_payload_bytes": payload},
            **kw,
        )

    def ag(name, output_bytes):
        if output_bytes % tp:
            raise ValueError("unequal TP gather shards")
        add(
            name,
            "fabric",
            operation=Operation("all_gather", "ring", ranks, output_bytes // tp),
        )

    embedding = work["bytes_by_op"]["token_embedding"]
    add("token_embedding", hbm_bytes=embedding)
    ar("embedding_ar", embedding)
    pending = _prefetch(graph, ranges, layers, tp, last)
    for layer, row in enumerate(layers):
        prefix = f"L{layer:02d}."
        s, b, f = row["stats"], row["bytes_by_op"], row["flops_by_op"]
        n = s["encoder_layer_tokens"] + s["decoder_layer_tokens"]
        if s["engram_tokens"]:
            add(
                "engram_rows",
                reads=pending.get(layer, ()),
                hbm_bytes=b["engram_device"] + b["engram_cache_fill"],
                meta={} if layer in pending else {"rank_reads": row["reads"]},
            )
            ag("engram_heads_ag", n * 24 * c["engram_head_dim"] * 2)
            add(
                "engram_wkv",
                flops=f["engram_projection"],
                hbm_bytes=b["engram_projection_weights"],
            )
            ag("engram_wkv_ag", n * (c["hc_mult"] + 1) * h * 2)
        if not s["window_rows_written"]:
            continue
        prev, published, index_in, selected, used, queries = _states(layer, ranges)
        # Separate projection matrices before and after the attention core.
        proj_a = c["num_attention_heads"] * c["head_dim"] * c["o_lora_rank"]
        proj_b = c["o_groups"] * c["o_lora_rank"] * h
        out_flops = 2 * n * (proj_a + proj_b)
        out_weights = (2 * proj_a + proj_b + (proj_b + 1023) // 1024) if n else 0
        add(
            "publish",
            reads=prev,
            writes=published,
            flops=f["attention_projection"] - out_flops + f["csa2_compress"],
            hbm_bytes=b["attention_weights"]
            - out_weights
            + b["compressor_weights"]
            + tp
            * (
                s["window_rows_written"] * SWA_ROW
                + s["owner_rows_written"] * (KV_ROW + INDEX_ROW)
            ),
        )
        if not n:
            continue
        if s["indexer_queries"]:
            add(
                "index",
                reads=index_in,
                flops=f["csa2_index"],
                hbm_bytes=b["index_weights"] + tp * s["index_rows_scored"] * INDEX_ROW,
            )
            ar("index_ar", 4 * s["index_rows_scored"], writes=selected)
        add(
            "attention",
            reads=used,
            flops=f["attention"],
            meta={"queries": queries},
            hbm_bytes=tp
            * (
                s["window_attention_rows"] * SWA_ROW
                + s["compressed_attention_rows"] * KV_ROW
            ),
        )
        add("output_projection", flops=out_flops, hbm_bytes=out_weights)
        ar("attention_ar", n * h * 2)
        add(
            "moe",
            flops=f["router"] + f["routed_moe"] + f["shared_moe"] + f["mhc"],
            hbm_bytes=sum(
                b[k + "_weights"]
                for k in ("router", "routed_expert", "shared_expert", "mhc")
            ),
        )
        ar("moe_ar", n * h * 2)
    prefix = ""
    head = work["flops_by_op"]["lm_head"]
    if head:
        add("lm_head", flops=head, hbm_bytes=work["bytes_by_op"]["lm_head_weights"])
        ag("vocab_ag", 4 * (head // (2 * h)))
