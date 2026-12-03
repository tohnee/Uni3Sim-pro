"""DSpark verifier/commit ledger and token-provenance oracle for logical KV rollback.

Input decisions come from a verifier (or an explicitly synthetic fixture). Cache
entries identify the canonical input positions and token IDs that produced them;
no weight tensors, CUDA pages, or physical deallocations are simulated here.
"""

from .ds41_model import state_bytes, text_config
from .metrics import integer


def _token(token):
    if integer(token, "token ID") >= text_config()["vocab_size"]:
        raise ValueError("token ID outside the 1017 vocabulary")
    return token


class RequestState:
    """One request immediately after prefill sampled its first pending token."""

    def __init__(
        self, request_id, prompt_ids, first_token, max_output_tokens, eos_ids=(), tp=4
    ):
        if not isinstance(request_id, str) or not request_id or not prompt_ids:
            raise ValueError("a request ID and nonempty prompt are required")
        self.request_id = request_id
        self.max_output_tokens = integer(max_output_tokens, "max output tokens", 1)
        self.eos_ids = frozenset(_token(i) for i in eos_ids)
        self.tp = tp
        self.output_ids = [_token(first_token)]
        prompt = [_token(i) for i in prompt_ids]
        state_bytes([len(prompt)], tp)  # validates TP and the checkpoint context limit
        self.before = len(prompt)
        self.round_index = 0
        c = text_config()
        self._ratios = {i: c["compress_ratios"][i] for i in c["kv_source_layer_ids"]}
        self._groups = {owner: [] for owner in self._ratios}
        self._tails = {owner: [] for owner in self._ratios}
        self._append_owner_rows(prompt)
        self._window = prompt[-c["sliding_window"] :]
        self._draft_window = self._window.copy()
        self.stop_reason = self._stop(first_token, 1)

    @property
    def finished(self):
        return self.stop_reason is not None

    def _stop(self, token, output_length):
        if token in self.eos_ids:
            return "eos"
        if output_length == self.max_output_tokens:
            return "length"
        return None

    def _append_owner_rows(self, tokens):
        # The index-key cache uses the same compressed token groups as the
        # owner's latent KV. Consumer and reindex layers alias those groups.
        for owner, ratio in self._ratios.items():
            groups, tail = self._groups[owner], self._tails[owner]
            for token in tokens:
                tail.append(token)
                if len(tail) == ratio:
                    groups.append(tuple(tail))
                    tail.clear()

    def kv_snapshot(self):
        """Return token IDs behind valid logical rows for an independent oracle."""
        return {
            "target_window": self._window.copy(),
            "draft_context_window": self._draft_window.copy(),
            "owner_groups": {
                owner: rows.copy() for owner, rows in self._groups.items()
            },
            "owner_tails": {owner: tail.copy() for owner, tail in self._tails.items()},
        }

    def _verify_kv(self, inputs, retained, raw_count):
        old_length = self.before
        window = text_config()["sliding_window"]
        staged_end = old_length + len(inputs)
        staged_bytes = state_bytes([staged_end], self.tp)
        old_window = self._window
        marks = {
            owner: (len(self._groups[owner]), tail.copy())
            for owner, tail in self._tails.items()
        }
        self._window = (old_window + inputs)[-window:]
        self._append_owner_rows(inputs)
        kept = inputs[:retained]
        if retained < len(inputs):
            # Rewind every owner, including a partial group crossing the round
            # boundary. Restore overwritten ring entries before replaying kept inputs.
            for owner, (count, partial) in marks.items():
                del self._groups[owner][count:]
                self._tails[owner] = partial
            self._append_owner_rows(kept)
            self._window = (old_window + kept)[-window:]
        # DSpark stages derive persistent context from target hiddens. Parallel
        # noise/draft queries are disposable; record eligible context for the
        # next draft pass, regardless of when a backend updates its physical KV.
        self._draft_window = (self._draft_window + kept)[-window:]
        self.before = old_length + retained
        return {
            "kind": "logical_token_provenance",
            "target_before": old_length,
            "target_staged": staged_end,
            "target_after_verifier": old_length + raw_count,
            "target_after": self.before,
            "target_rolled_back_positions": len(inputs) - retained,
            "verifier_rejected_positions": len(inputs) - raw_count,
            "stop_trim_positions": raw_count - retained,
            "target_bytes_staged": staged_bytes,
            "target_bytes_after": state_bytes([self.before], self.tp),
            "draft_context_before": old_length,
            "draft_context_after": self.before,
            "draft_context_window_rows": len(self._draft_window),
            "draft_context_omitted_positions": len(inputs) - retained,
        }

    def apply_round(self, proposed_ids, accepted_count, sampled_id):
        """Apply raw verifier prefix length and its one residual/bonus sample.

        With zero candidates the trailing token is an ordinary target sample.
        The raw verifier count, before request stops, determines the boundary.
        Repeated IDs in a proposal carry no information about acceptance.
        """
        if self.finished:
            raise ValueError("cannot verify another block for a finished request")
        proposed = [_token(i) for i in proposed_ids]
        k = len(proposed)
        if k > text_config()["dspark_block_size"]:
            raise ValueError("proposal exceeds the 1017 DSpark block width")
        n = integer(accepted_count, "accepted prefix length")
        if n > k:
            raise ValueError("accepted prefix exceeds proposal length")
        sample = _token(sampled_id)
        raw = proposed[:n] + [sample]
        committed = []
        stop = None
        for token in raw:
            committed.append(token)
            stop = self._stop(token, len(self.output_ids) + len(committed))
            if stop is not None:
                break
        before = self.before
        # The existing last output was sampled but has not been computed. A
        # width-k verifier consumes that pending input plus k proposed inputs.
        kv = self._verify_kv([self.output_ids[-1], *proposed], len(committed), len(raw))
        self.output_ids.extend(committed)
        self.stop_reason = stop
        event = {
            "request_id": self.request_id,
            "round_index": self.round_index,
            "before": before,
            "proposed_ids": proposed,
            "accepted_count": n,
            "accepted_ids": proposed[:n],
            "rejected_ids": proposed[n:],
            "first_rejected_id": proposed[n] if n < k else None,
            "discarded_suffix_ids": proposed[n + 1 :],
            "replacement_id": sample if n < k else None,
            "bonus_id": sample if k and n == k else None,
            "sampled_id": sample,
            "raw_sampled_ids": raw,
            "committed_ids": committed,
            "stop_reason": stop,
            "finished": self.finished,
            "kv": kv,
        }
        self.round_index += 1
        return event
