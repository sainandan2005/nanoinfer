"""Byte-for-byte tokenizer parity against the reference `tokenizers` library.

`docs/design-decisions.md` claims the hand-written BPE matches Hugging Face on a
sample corpus. That claim used to be unverifiable -- no script, fixture, or CI job
existed -- so it is replaced here by something a reviewer can run:

    pip install -e ".[parity]"
    python bench/diagnostics/tokenizer_parity.py \
        --tokenizer-json path/to/smollm2/tokenizer.json \
        --tokenizer-json path/to/qwen2.5/tokenizer.json

The fixture (`parity_texts.json`, committed next to this file) is the corpus; the
report is exact-match counts per tokenizer, and the exit code is non-zero when a
tokenizer misses more texts than `--max-mismatches` allows. CI downloads only the
`tokenizer.json` files (a few MB) and runs this, so the claim stays checkable.

Deliberately offline: the script never calls the network itself.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

FIXTURE = Path(__file__).resolve().parent / "parity_texts.json"


def load_texts(path: Path) -> list[str]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    texts = payload["texts"] if isinstance(payload, dict) else payload
    if not isinstance(texts, list) or not all(isinstance(text, str) for text in texts):
        raise SystemExit(f"{path}: expected a JSON list of strings")
    return texts


def compare(ours, reference, texts: list[str]) -> list[tuple[str, list[int], list[int]]]:
    """Return (text, our ids, reference ids) for every text that differs."""
    mismatches = []
    for text in texts:
        try:
            our_ids = list(ours.encode(text, add_special_tokens=False))
        except Exception as exc:  # noqa: BLE001 - report, never crash the run
            raise SystemExit(f"nanoinfer tokenizer raised on {text!r}: {exc}") from exc
        ref_ids = list(reference.encode(text, add_special_tokens=False).ids)
        if our_ids != ref_ids:
            mismatches.append((text, our_ids, ref_ids))
    return mismatches


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--tokenizer-json",
        action="append",
        default=[],
        help="path to a reference tokenizer.json (repeatable)",
    )
    parser.add_argument("--texts", default=str(FIXTURE), help="fixture of sample texts")
    parser.add_argument(
        "--max-mismatches",
        type=int,
        default=0,
        help="allow this many differing texts per tokenizer (documented approximations)",
    )
    parser.add_argument("--show", type=int, default=3, help="mismatches to print per tokenizer")
    args = parser.parse_args(argv)

    try:
        from tokenizers import Tokenizer as ReferenceTokenizer
    except ImportError:
        print(
            "skip: the reference implementation is not installed.\n"
            '      pip install -e ".[parity]"  (installs `tokenizers`)',
            file=sys.stderr,
        )
        return 2

    if not args.tokenizer_json:
        parser.error("at least one --tokenizer-json is required")

    from nanoinfer.tokenizer.bpe import Tokenizer

    texts = load_texts(Path(args.texts))
    print(f"{len(texts)} fixture texts from {args.texts}")

    failures = 0
    for path_string in args.tokenizer_json:
        path = Path(path_string)
        if not path.exists():
            print(f"{path}: not found", file=sys.stderr)
            failures += 1
            continue
        ours = Tokenizer.from_file(path)
        reference = ReferenceTokenizer.from_file(str(path))
        mismatches = compare(ours, reference, texts)
        exact = len(texts) - len(mismatches)
        label = path.parent.name or path.name
        print(f"{label:24s} {exact}/{len(texts)} texts byte-identical", end="")
        if mismatches:
            print(f"  ({len(mismatches)} mismatch(es); allowed {args.max_mismatches})")
            for text, our_ids, ref_ids in mismatches[: args.show]:
                preview = text if len(text) <= 40 else text[:37] + "..."
                # The console may be a legacy codepage; escape so a CJK/emoji
                # mismatch never crashes the report.
                print(f"    {preview!a}\n      ours: {our_ids[:12]}\n      ref : {ref_ids[:12]}")
        else:
            print()
        if len(mismatches) > args.max_mismatches:
            failures += 1

    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
