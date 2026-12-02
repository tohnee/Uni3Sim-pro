"""Rebuild the MIT checkpoint tokenizer's compressed ID map from a local tokenizer.json."""

import argparse
import hashlib
import struct
import zlib
from pathlib import Path


def main():
    from tokenizers import Regex, Tokenizer, normalizers

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tokenizer", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    raw = args.tokenizer.read_bytes()
    if (
        hashlib.sha256(raw).hexdigest()
        != "c90dfa01249db1be4245780a052ede752e1361c612ac6d08e2bdada7d599476b"
    ):
        parser.error("expected the pinned DeepSeek 1017 tokenizer.json")
    tok = Tokenizer.from_str(raw.decode())
    normalizer = normalizers.Sequence(
        [
            normalizers.NFKC(),
            normalizers.NFD(),
            normalizers.StripAccents(),
            normalizers.Lowercase(),
            normalizers.Replace(Regex(r"[ \t\r\n]+"), " "),
            normalizers.Replace(Regex("^ $"), "\ue000"),
            normalizers.Strip(),
            normalizers.Replace("\ue000", " "),
        ]
    )
    keys = {}
    ids = []
    for i in range(tok.get_vocab_size()):
        txt = tok.decode([i], skip_special_tokens=False)
        key = (
            tok.id_to_token(i)
            if "\ufffd" in txt
            else normalizer.normalize_str(txt) or txt
        )
        ids.append(keys.setdefault(key, len(keys)))
    if len(keys) != 99092:
        raise ValueError(f"expected 99092 compressed IDs, found {len(keys)}")
    payload = struct.pack(f"<{len(ids)}I", *ids)
    args.output.write_bytes(zlib.compress(payload, 9))
    print(
        f"{len(ids)} token IDs, {len(keys)} normalized IDs, raw SHA256 {hashlib.sha256(payload).hexdigest()}"
    )


if __name__ == "__main__":
    main()
