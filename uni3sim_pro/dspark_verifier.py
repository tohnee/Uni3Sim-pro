"""Independent scalar check of vLLM 0.34 DSpark block verification (Sun et al.).

Rows are normalized next-token probabilities conditioned on the proposed prefix,
after applying sampling constraints. Supply independent uniforms for the
acceptance tests and the terminal categorical draw. The latter uses inverse CDF
and has the distribution of a Gumbel-max sample, without reproducing CUDA RNG.
"""

import argparse
import json
import math
from pathlib import Path

from scripts.measure_collectives import save_new

from .ds41_model import MODEL, REVISION, text_config
from .metrics import integer


def _proposal(proposed_ids):
    if len(proposed_ids) > text_config()["dspark_block_size"]:
        raise ValueError("proposal exceeds the 1017 block size")
    if any(integer(i, "token ID") >= text_config()["vocab_size"] for i in proposed_ids):
        raise ValueError("token ID outside 1017 vocabulary")
    return list(proposed_ids)


def verify_greedy(proposed_ids, target_argmax_ids):
    """At temperature zero the target compares argmax IDs up to the first mismatch."""
    proposed = _proposal(proposed_ids)
    if len(target_argmax_ids) != len(proposed) + 1:
        raise ValueError("target must include one bonus position")
    for token in target_argmax_ids:
        if integer(token, "target argmax ID") >= text_config()["vocab_size"]:
            raise ValueError("target argmax ID outside 1017 vocabulary")
    n = next(
        (i for i, token in enumerate(proposed) if target_argmax_ids[i] != token),
        len(proposed),
    )
    return n, target_argmax_ids[n]


def _residual(ratio, target, draft):
    return [max(0.0, ratio * p - q) for p, q in zip(target, draft, strict=True)]


def _check_row(row, width):
    if (
        len(row) != width
        or any(
            type(x) not in (int, float) or not math.isfinite(x) or x < 0 or x > 1
            for x in row
        )
        or not math.isclose(math.fsum(row), 1.0, rel_tol=1e-12, abs_tol=1e-12)
    ):
        raise ValueError(
            "probability row must be finite, normalized, and have common vocabulary"
        )


def _uniform(x):
    if type(x) not in (int, float) or not 0 < x < 1:
        raise ValueError("uniform draws must lie strictly between zero and one")
    return x


def verify_block(proposed_ids, target_probs, draft_probs, accept_draws, sample_draw):
    """Return the longest accepted prefix and one sample from the proper tail distribution."""
    proposed = _proposal(proposed_ids)
    k = len(proposed)
    if len(target_probs) != k + 1 or len(draft_probs) != k or len(accept_draws) != k:
        raise ValueError("expected k draft rows and uniforms, and k+1 target rows")
    width = len(target_probs[0])
    if not 0 < width <= text_config()["vocab_size"] or any(
        i >= width for i in proposed
    ):
        raise ValueError("token ID or row width outside the supplied vocabulary")
    for row in [*draft_probs, *target_probs]:
        _check_row(row, width)
    for u in [*accept_draws, sample_draw]:
        _uniform(u)

    # p_i = min(1, p_(i-1) * target_i[x_i] / draft_i[x_i]).
    # Check all boundaries: a successful later draw can recover an earlier boundary.
    ratios = [1.0]
    thresholds = []
    accepted = 0
    log_ratio = 0.0
    for i, token in enumerate(proposed):
        q = draft_probs[i][token]
        if q == 0:
            raise ValueError(
                "proposed token has zero probability under draft distribution"
            )
        p = target_probs[i][token]
        log_ratio = min(0.0, log_ratio + math.log(p) - math.log(q)) if p else -math.inf
        ratio = math.exp(log_ratio)
        ratios.append(ratio)
        h = ratio
        if i + 1 < k:
            mass = math.fsum(_residual(ratio, target_probs[i + 1], draft_probs[i + 1]))
            denom = mass + (1.0 - ratio)
            h = mass / denom if denom > 0 else 1.0
        thresholds.append(h)
        if accept_draws[i] <= h:
            accepted = i + 1

    tail = list(target_probs[accepted])
    if accepted < k:
        weights = _residual(ratios[accepted], tail, draft_probs[accepted])
        mass = math.fsum(weights)
        if mass <= 0:
            raise ValueError("zero residual encountered after rejection")
        tail = [v / mass for v in weights]
    cumulative = 0.0
    sampled = None
    for i, prob in enumerate(tail):
        if prob > 0:
            sampled = i
            cumulative += prob
            if sample_draw < cumulative:
                break
    return {
        "proposed_ids": proposed,
        "accepted_count": accepted,
        "sampled_id": sampled,
        "raw_sampled_ids": [*proposed[:accepted], sampled],
        "thresholds": thresholds,
        "prefix_ratios": ratios[1:],
        "tail_distribution": tail,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = verify_block(**json.loads(args.input.read_text()))
    save_new(
        args.out,
        dict(
            model=MODEL,
            revision=REVISION,
            source_kind="cpu_scalar_block_verifier",
            hardware_run_performed=False,
            **result,
        ),
    )


if __name__ == "__main__":
    main()
