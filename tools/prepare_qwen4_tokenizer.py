#!/usr/bin/env python3
"""Build a tokenizer-compat directory from the native Qwen4 tiktoken tokenizer.

Reads ``tiktoken.model`` and ``tokenizer_config.json`` from a native Qwen4
source directory and writes a HuggingFace-format ``tokenizer.json`` (byte-level
BPE in the GPT-2 ``bytes_to_unicode`` representation, the format upstream
Qwen4 ships in its own ``tokenizer-compat/``) plus an adapted
``tokenizer_config.json`` into a NEW output directory. No checkpoint Python
(``tokenization_qwen4.py``, ``encoding_qwen4.py``) is imported or executed;
the source directory is never written.

Merge recovery: tiktoken.model stores ``base64(token) rank`` lines and no merge
pairs. Ranks 0..255 are the 256 single bytes in ``bytes_to_unicode`` order;
every higher rank is a merge. tiktoken merges any adjacent pair whose
concatenation is a vocabulary token, by lowest resulting rank, so the faithful
merge list is every pair (L, R) with rank(L) < rank(L+R) > rank(R), ordered by
(result rank, left rank, right rank). Tokens without such a split stay merge
entries and remain unreachable, exactly as in the reference.

Parity: when ``tiktoken`` and ``tokenizers`` are importable, the built tokenizer
is compared with an independent ``tiktoken.Encoding`` reference (same ranks,
config ``pretokenize_regex``, decoded special tokens) on fixed representative
cases before the output directory is published. The 243 reserved padding slots
(248077..248319) are deliberately absent, as in upstream; text that looks like a
reserved placeholder encodes as ordinary text in both.

Fail closed: any structural deviation from the reviewed native format (bad
ranks, foreign tokenizer class, non-contiguous special IDs, unknown bos/eos/
pad/unk references, parity mismatch) exits nonzero without publishing.

Usage: prepare_qwen4_tokenizer.py SOURCE_DIR OUTPUT_DIR [--skip-parity]
Prints a JSON receipt on stdout. Exit 0 on success, 1 on any failure.
"""

import argparse
import base64
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile

TOKENIZER_CLASS = "TokenizersBackend"


class PrepareError(Exception):
    """A fail-closed condition; the message is the operator diagnostic."""


def bytes_to_unicode():
    """The standard GPT-2 byte-to-char mapping; (char_by_byte, byte_order)."""
    bs = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, cs)), bs


def parse_tiktoken_model(path):
    """Parse and validate the native mergeable-ranks file; return {rank: bytes}."""
    try:
        blob = Path(path).read_bytes()
    except OSError as exc:
        raise PrepareError(f"cannot read {path}: {exc}") from exc
    rank_to_bytes = {}
    for lineno, line in enumerate(blob.split(b"\n"), 1):
        line = line.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) != 2:
            raise PrepareError(f"tiktoken.model line {lineno}: expected '<base64> <rank>'")
        try:
            raw = base64.b64decode(parts[0], validate=True)
        except Exception:
            raise PrepareError(f"tiktoken.model line {lineno}: invalid base64 token") from None
        if not raw:
            raise PrepareError(f"tiktoken.model line {lineno}: empty token")
        if not parts[1].isdigit():
            raise PrepareError(f"tiktoken.model line {lineno}: rank is not a non-negative integer")
        rank = int(parts[1])
        if rank in rank_to_bytes:
            raise PrepareError(f"tiktoken.model line {lineno}: duplicate rank {rank}")
        rank_to_bytes[rank] = raw
    if not rank_to_bytes:
        raise PrepareError("tiktoken.model contains no tokens")
    count = len(rank_to_bytes)
    if sorted(rank_to_bytes) != list(range(count)):
        raise PrepareError(f"tiktoken.model ranks must be a contiguous 0..{count - 1} permutation")
    if count < 256:
        raise PrepareError(f"tiktoken.model has {count} tokens; byte-level BPE needs at least 256")
    _, byte_order = bytes_to_unicode()
    for rank in range(256):
        if rank_to_bytes[rank] != bytes([byte_order[rank]]):
            raise PrepareError(
                f"tiktoken.model rank {rank} is not the byte {byte_order[rank]} of the "
                "bytes_to_unicode order; unsupported base vocabulary"
            )
    return rank_to_bytes


def load_native_config(path, base_count):
    """Parse and validate the native tokenizer_config.json; return the dict."""
    try:
        config = json.loads(Path(path).read_text(encoding="utf-8"))
    except OSError as exc:
        raise PrepareError(f"cannot read {path}: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise PrepareError(f"{path} is not valid JSON: {exc}") from exc
    if not isinstance(config, dict):
        raise PrepareError(f"{path} must contain a JSON object")
    if config.get("tokenizer_class") != "Qwen4Tokenizer":
        raise PrepareError(
            f"unsupported tokenizer variant: tokenizer_class {config.get('tokenizer_class')!r} "
            "is not the reviewed native Qwen4Tokenizer"
        )
    pattern = config.get("pretokenize_regex")
    if not isinstance(pattern, str) or not pattern:
        raise PrepareError("tokenizer_config.json pretokenize_regex must be a non-empty string")
    decoder = config.get("added_tokens_decoder")
    if not isinstance(decoder, dict) or not decoder:
        raise PrepareError("tokenizer_config.json added_tokens_decoder must be a non-empty object")
    ids, contents = [], set()
    for key, entry in decoder.items():
        if not isinstance(key, str) or not key.isdigit():
            raise PrepareError(f"added_tokens_decoder key {key!r} is not a decimal ID string")
        if not isinstance(entry, dict):
            raise PrepareError(f"added token {key} must be an object")
        content = entry.get("content")
        if not isinstance(content, str) or not content:
            raise PrepareError(f"added token {key} content must be a non-empty string")
        for flag in ("lstrip", "rstrip", "normalized", "single_word", "special"):
            if not isinstance(entry.get(flag), bool):
                raise PrepareError(f"added token {key} flag {flag} must be a boolean")
        if content in contents:
            raise PrepareError(f"duplicate added token content: {content!r}")
        contents.add(content)
        ids.append(int(key))
    if sorted(ids) != list(range(base_count, base_count + len(ids))):
        raise PrepareError(
            f"added token IDs must be contiguous starting at the base vocabulary size "
            f"{base_count}; got {sorted(ids)}"
        )
    for name in ("bos_token", "eos_token", "pad_token", "unk_token"):
        token = config.get(name)
        if token is not None and (not isinstance(token, str) or token not in contents):
            raise PrepareError(f"{name} references unknown special token {token!r}")
    return config


def build_tokenizer_doc(rank_to_bytes, config):
    """Assemble the HF tokenizer.json document; vocab IDs are the tiktoken ranks."""
    b2u, _ = bytes_to_unicode()
    escape = lambda raw: "".join(chr(b2u[b]) for b in raw)
    count = len(rank_to_bytes)
    bytes_to_rank = {raw: rank for rank, raw in rank_to_bytes.items()}
    vocab = {escape(rank_to_bytes[rank]): rank for rank in range(count)}
    pairs = set()
    for rank in range(256, count):
        raw = rank_to_bytes[rank]
        for cut in range(1, len(raw)):
            left, right = raw[:cut], raw[cut:]
            left_rank = bytes_to_rank.get(left)
            right_rank = bytes_to_rank.get(right)
            if left_rank is not None and right_rank is not None and left_rank < rank and right_rank < rank:
                pairs.add((rank, left_rank, right_rank))
    merges = [
        escape(rank_to_bytes[left]) + " " + escape(rank_to_bytes[right]) for _, left, right in sorted(pairs)
    ]
    added = [
        {
            "id": int(key),
            "content": entry["content"],
            "single_word": entry["single_word"],
            "lstrip": entry["lstrip"],
            "rstrip": entry["rstrip"],
            "normalized": entry["normalized"],
            "special": entry["special"],
        }
        for key, entry in sorted(config["added_tokens_decoder"].items(), key=lambda kv: int(kv[0]))
    ]
    return {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": added,
        "normalizer": None,
        "pre_tokenizer": {
            "type": "Sequence",
            "pretokenizers": [
                {
                    "type": "Split",
                    "pattern": {"Regex": config["pretokenize_regex"]},
                    "behavior": "Isolated",
                    "invert": False,
                },
                {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": False, "use_regex": False},
            ],
        },
        "post_processor": {
            "type": "ByteLevel",
            "add_prefix_space": False,
            "trim_offsets": False,
            "use_regex": False,
        },
        "decoder": {
            "type": "ByteLevel",
            "add_prefix_space": False,
            "trim_offsets": False,
            "use_regex": False,
        },
        "model": {
            "type": "BPE",
            "dropout": None,
            "unk_token": None,
            "continuing_subword_prefix": None,
            "end_of_word_suffix": None,
            "fuse_unk": False,
            "byte_fallback": False,
            "vocab": vocab,
            "merges": merges,
        },
    }


def compat_config(native):
    """Adapt the native config: built-in backend class, no remote-code metadata."""
    adapted = dict(native)
    adapted.pop("auto_map", None)
    adapted["tokenizer_class"] = TOKENIZER_CLASS
    return adapted


def parity_cases():
    """Fixed representative cases; deterministic, no RNG library dependence."""
    cases = [
        "",
        " ",
        "a",
        "the",
        "Hello, world!",
        "The quick brown fox jumps over the lazy dog.",
        "def merge(a, b):\n    return sorted(a + b)\n",
        "中文测试，tokenization parity。",
        "emoji: 🎉🚀💡 café naïve résumé",
        "tab\tand newline\nand cr\r",
        "<|im_start|>system\nYou are helpful.<|im_end|>\n<|im_start|>user\nHi<|im_end|>",
        "<think>reasoning</think><tool_call>\n<function=f>\n</function>\n</tool_call>",
        "text _middle  text",
        "Ġ",
        "ĠĠ",
        "        ",
        "aaaaaaaa",
        "the the the the",
        "abcdabcdabcd" * 10,
        "\x00\x01\x1f\x7f",
        "0123456789" * 50,
        "'s 't 're 've 'm 'll 'd contractions",
        "line1\nline2\r\nline3\n\n\nline4",
        "¡¢£¤¥¦§¨©ª«¬®¯°±²³´µ¶·¸¹º»¼½¾¿",
        "Ā-ÿ Latin-1 supplement: ĸĹĺĽĿŁŊŌ",
        "mixed 中文 emoji 🎉 end",
        "<|reserved_token_248077|>",
        "<|fim_prefix|>code<|fim_suffix|>",
        "trailing spaces   ",
        "  leading spaces",
        "a b c d e f g h i j k l m n o p",
        "x" * 1000,
        " " * 1000,
        "\n" * 100,
        "é́",
        "ｆｕｌｌｗｉｄｔｈ",
    ]
    alphabet = list(
        "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
        ' .,;:!?-+*/()[]{}<>@#$%&=_|~`^"中文🎉\t\n\x00'
    )
    state = 20261214
    for _ in range(12):
        for _ in range(50 + state % 3951):
            state = (state * 1103515245 + 12345) % 2**31
        length = 50 + state % 3951
        piece = []
        for _ in range(length):
            state = (state * 1103515245 + 12345) % 2**31
            piece.append(alphabet[state % len(alphabet)])
        cases.append("".join(piece))
    return cases


def run_parity(tokenizer_path, rank_to_bytes, config):
    """Compare the built tokenizer with an independent tiktoken reference."""
    try:
        import tiktoken
        from tokenizers import Tokenizer
    except ImportError as exc:
        return {"status": "skipped", "reason": f"parity dependencies unavailable: {exc}"}
    specials = {entry["content"]: int(key) for key, entry in config["added_tokens_decoder"].items()}
    reference = tiktoken.Encoding(
        name="prepare-qwen4-parity-reference",
        pat_str=config["pretokenize_regex"],
        mergeable_ranks={raw: rank for rank, raw in rank_to_bytes.items()},
        special_tokens=specials,
    )
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    cases = parity_cases()
    failures = []
    for index, text in enumerate(cases):
        want = reference.encode(text, allowed_special="all")
        got = tokenizer.encode(text, add_special_tokens=False).ids
        if want != got:
            failures.append({"case": index, "kind": "encode", "text": text[:80]})
        elif tokenizer.decode(got, skip_special_tokens=False) != text:
            failures.append({"case": index, "kind": "decode", "text": text[:80]})
        if len(failures) >= 10:
            break
    if failures:
        return {"status": "failed", "cases": len(cases), "failures": failures}
    return {"status": "passed", "cases": len(cases)}


def file_stamp(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return {"sha256": digest.hexdigest(), "bytes": Path(path).stat().st_size}


def write_synced(path, text):
    with Path(path).open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(text)
        handle.flush()
        os.fsync(handle.fileno())


def main(argv=None):
    parser = argparse.ArgumentParser(prog="prepare_qwen4_tokenizer.py", description=__doc__.splitlines()[0])
    parser.add_argument("source", type=Path, help="native Qwen4 tokenizer directory")
    parser.add_argument("output", type=Path, help="NEW tokenizer-compat directory to create")
    parser.add_argument(
        "--skip-parity",
        action="store_true",
        help="do not run the tiktoken parity check even when dependencies exist",
    )
    args = parser.parse_args(argv)
    source, output = args.source, args.output
    if not source.is_dir():
        raise PrepareError(f"source directory not found: {source}")
    if output.exists():
        raise PrepareError(f"output already exists (refusing to clobber): {output}")
    rank_to_bytes = parse_tiktoken_model(source / "tiktoken.model")
    config = load_native_config(source / "tokenizer_config.json", len(rank_to_bytes))
    doc = build_tokenizer_doc(rank_to_bytes, config)
    adapted = compat_config(config)
    parent = output.parent
    parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".prepare-qwen4-", dir=parent))
    try:
        tokenizer_path = staging / "tokenizer.json"
        config_path = staging / "tokenizer_config.json"
        write_synced(tokenizer_path, json.dumps(doc, ensure_ascii=False, separators=(",", ":")))
        write_synced(config_path, json.dumps(adapted, ensure_ascii=False, indent=2) + "\n")
        parity = (
            {"status": "skipped", "reason": "--skip-parity"}
            if args.skip_parity
            else run_parity(tokenizer_path, rank_to_bytes, config)
        )
        if parity["status"] == "failed":
            raise PrepareError(f"tokenizer parity check failed: {json.dumps(parity['failures'])}")

        def fsync_dir():
            dir_fd = os.open(parent, os.O_DIRECTORY)
            try:
                os.fsync(dir_fd)
            finally:
                os.close(dir_fd)

        fsync_dir()
        os.rename(staging, output)
        fsync_dir()
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    receipt = {
        "kind": "prepare-qwen4-tokenizer",
        "source": {
            "path": str(source),
            "tiktoken.model": file_stamp(source / "tiktoken.model"),
            "tokenizer_config.json": file_stamp(source / "tokenizer_config.json"),
        },
        "output": {
            "path": str(output),
            "tokenizer.json": file_stamp(output / "tokenizer.json"),
            "tokenizer_config.json": file_stamp(output / "tokenizer_config.json"),
        },
        "counts": {
            "vocab": len(doc["model"]["vocab"]),
            "merges": len(doc["model"]["merges"]),
            "added_tokens": len(doc["added_tokens"]),
        },
        "parity": parity,
    }
    print(json.dumps(receipt, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except PrepareError as error:
        print(f"prepare_qwen4_tokenizer: {error}", file=sys.stderr)
        sys.exit(1)
