"""Tests for UTF-8-safe streaming detokenization.

The central contract: concatenating every ``feed`` return value must equal a one-shot
``Tokenizer.decode`` of the same ids, and no ``U+FFFD`` may appear just because a
multi-byte character happened to straddle token boundaries.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest

from nanoinfer.tokenizer import IncrementalDetokenizer, Tokenizer, bytes_to_unicode

REPLACEMENT_CHARACTER = "\ufffd"

STREAMED_TEXTS = [
    "",
    " ",
    "hello world",
    "Hello, world! 123 it's fine",
    "emoji 😀🎉",
    "ZWJ 👨‍👩‍👧‍👦",
    "CJK 中文测试 日本語 한국어",
    "RTL עברית العربية",
    "combining e\u0301 n\u0303",
    "astral 𝕳𝖊𝖑𝖑𝖔",
    "line1\nline2\tTabbed",
]


def _tokenizer(
    tmp_path: Path,
    added_tokens: Sequence[dict[str, Any]] = (),
    extra_vocab: Sequence[str] = (),
    merges: Sequence[Sequence[str]] = (),
) -> Tokenizer:
    table = bytes_to_unicode()
    vocab = {table[byte]: byte for byte in range(256)}
    next_id = 256
    for token in extra_vocab:
        if token not in vocab:
            vocab[token] = next_id
            next_id += 1
    bytelevel = {
        "type": "ByteLevel",
        "add_prefix_space": False,
        "use_regex": True,
    }
    payload = {
        "version": "1.0",
        "added_tokens": list(added_tokens),
        "normalizer": None,
        "pre_tokenizer": bytelevel,
        "post_processor": None,
        "decoder": bytelevel,
        "model": {
            "type": "BPE",
            "dropout": None,
            "unk_token": None,
            "continuing_subword_prefix": None,
            "end_of_word_suffix": None,
            "fuse_unk": False,
            "byte_fallback": False,
            "ignore_merges": False,
            "vocab": vocab,
            "merges": list(merges),
        },
    }
    (tmp_path / "tokenizer.json").write_text(
        json.dumps(payload, ensure_ascii=False), encoding="utf-8"
    )
    return Tokenizer.from_file(tmp_path)


def _feed_one_at_a_time(
    detokenizer: IncrementalDetokenizer, ids: Sequence[int]
) -> list[str]:
    return [detokenizer.feed([token_id]) for token_id in ids]


@pytest.mark.parametrize("text", STREAMED_TEXTS)
def test_streamed_chunks_concatenate_to_one_shot_decode(
    tmp_path: Path, text: str
) -> None:
    tokenizer = _tokenizer(tmp_path)
    ids = tokenizer.encode(text)
    detokenizer = IncrementalDetokenizer(tokenizer)
    chunks = _feed_one_at_a_time(detokenizer, ids)
    assert "".join(chunks) == tokenizer.decode(ids)
    assert "".join(chunks) == text
    assert detokenizer.text == text
    assert REPLACEMENT_CHARACTER not in "".join(chunks)


def test_three_byte_character_split_across_three_tokens(tmp_path: Path) -> None:
    tokenizer = _tokenizer(tmp_path)
    detokenizer = IncrementalDetokenizer(tokenizer)
    cjk_bytes = "中".encode()
    assert len(cjk_bytes) == 3
    assert detokenizer.feed([cjk_bytes[0]]) == ""
    assert detokenizer.feed([cjk_bytes[1]]) == ""
    assert REPLACEMENT_CHARACTER not in detokenizer.text
    assert detokenizer.feed([cjk_bytes[2]]) == "中"
    assert detokenizer.text == "中"


def test_emoji_split_across_four_byte_tokens(tmp_path: Path) -> None:
    tokenizer = _tokenizer(tmp_path)
    detokenizer = IncrementalDetokenizer(tokenizer)
    emoji_bytes = "😀".encode()
    assert len(emoji_bytes) == 4
    chunks = _feed_one_at_a_time(detokenizer, list(emoji_bytes))
    assert all(chunk == "" for chunk in chunks[:3])
    assert chunks[3] == "😀"
    assert "".join(chunks) == tokenizer.decode(list(emoji_bytes))
    assert REPLACEMENT_CHARACTER not in "".join(chunks)


def test_character_split_across_two_multi_byte_tokens(tmp_path: Path) -> None:
    # The emoji's four bytes are carried by two two-byte merge tokens, so neither
    # token on its own is a valid UTF-8 sequence.
    table = bytes_to_unicode()
    first = table[0xF0] + table[0x9F]
    second = table[0x98] + table[0x80]
    tokenizer = _tokenizer(
        tmp_path,
        extra_vocab=[first, second],
        merges=[
            [table[0xF0], table[0x9F]],
            [table[0x98], table[0x80]],
        ],
    )
    assert tokenizer.encode("😀") == [256, 257]
    detokenizer = IncrementalDetokenizer(tokenizer)
    assert detokenizer.feed([256]) == ""
    assert detokenizer.feed([257]) == "😀"
    assert detokenizer.text == "😀"


def test_special_tokens_are_not_streamed(tmp_path: Path) -> None:
    tokenizer = _tokenizer(
        tmp_path,
        added_tokens=[{"id": 256, "content": "<|im_end|>", "special": True}],
    )
    detokenizer = IncrementalDetokenizer(tokenizer)
    assert detokenizer.feed([256]) == ""
    assert detokenizer.text == ""
    assert detokenizer.feed([104, 105]) == "hi"
    assert detokenizer.feed([256]) == ""
    assert detokenizer.text == "hi"


def test_non_special_added_token_is_streamed_as_content(tmp_path: Path) -> None:
    tokenizer = _tokenizer(
        tmp_path,
        added_tokens=[{"id": 256, "content": "cat", "special": False}],
    )
    detokenizer = IncrementalDetokenizer(tokenizer)
    assert detokenizer.feed([256]) == "cat"
    assert detokenizer.feed(tokenizer.encode(" dog")) == " dog"
    assert detokenizer.text == "cat dog"


def test_feed_returns_only_new_text_and_text_accumulates(tmp_path: Path) -> None:
    tokenizer = _tokenizer(tmp_path)
    detokenizer = IncrementalDetokenizer(tokenizer)
    ids = tokenizer.encode("Hello 中文")
    first = detokenizer.feed(ids[:2])
    second = detokenizer.feed(ids[2:])
    assert first == "He"
    assert second == tokenizer.decode(ids[2:])
    assert detokenizer.text == "Hello 中文"
    assert detokenizer.feed([]) == ""


def test_flush_releases_a_truncated_sequence_as_replacement(tmp_path: Path) -> None:
    tokenizer = _tokenizer(tmp_path)
    detokenizer = IncrementalDetokenizer(tokenizer)
    assert detokenizer.feed([0xF0]) == ""  # first byte of a 4-byte sequence
    assert detokenizer.text == ""
    assert detokenizer.flush() == REPLACEMENT_CHARACTER
    assert detokenizer.text == REPLACEMENT_CHARACTER
