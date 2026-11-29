"""Tests for the byte-level BPE tokenizer: loading, merging, added tokens, templates.

Every fixture is generated programmatically and written to ``tmp_path``; nothing here
touches the network or a real model download. The tiny vocabularies are chosen so the
expected merges can be reasoned about by hand.
"""

from __future__ import annotations

import json
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest

from nanoinfer.tokenizer import (
    TemplateError,
    Tokenizer,
    TokenizerError,
    UnsupportedTokenizerFeature,
    bytes_to_unicode,
)

BYTELEVEL: dict[str, Any] = {
    "type": "ByteLevel",
    "add_prefix_space": False,
    "use_regex": True,
}

PLAIN_CHATML = (
    r"{% for message in messages %}"
    r"{{ '<|im_start|>' + message['role'] + '\n' + message['content'] + '<|im_end|>' + '\n' }}"
    r"{% endfor %}"
    r"{% if add_generation_prompt %}{{ '<|im_start|>assistant\n' }}{% endif %}"
)

SMOLLM_CHATML = (
    r"{% for message in messages %}"
    r"{% if loop.first and messages[0]['role'] != 'system' %}"
    r"{{ '<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n' }}"
    r"{% endif %}"
    r"{{'<|im_start|>' + message['role'] + '\n' + message['content'] + '<|im_end|>' + '\n'}}"
    r"{% endfor %}"
    r"{% if add_generation_prompt %}{{ '<|im_start|>assistant\n' }}{% endif %}"
)

MESSAGES = [
    {"role": "user", "content": "Hi"},
    {"role": "assistant", "content": "Hello!"},
]
EXPECTED_CHATML = (
    "<|im_start|>user\nHi<|im_end|>\n"
    "<|im_start|>assistant\nHello!<|im_end|>\n"
    "<|im_start|>assistant\n"
)

NASTY_STRINGS = [
    "",
    " ",
    "   ",
    "\n",
    "\n\r\n\t",
    "hello world",
    "Hello, world! 123 it's fine",
    "  leading and trailing   ",
    "emoji 😀🎉",
    "flag 🇺🇸",
    "ZWJ family 👨‍👩‍👧‍👦",
    "CJK 中文测试 日本語 한국어",
    "RTL עברית العربية",
    "combining e\u0301 n\u0303",
    "\u0301\u0302 leading marks",
    "astral 𝕳𝖊𝖑𝖑𝖔",
    "\u2028\u2029 separators",
    "\x00\x01 control bytes",
    "a" * 512,
]


def _bytelevel_vocab(extra_tokens: Sequence[str] = ()) -> dict[str, int]:
    """All 256 byte-alphabet tokens (id == byte value) plus named merge results."""
    table = bytes_to_unicode()
    vocab = {table[byte]: byte for byte in range(256)}
    next_id = 256
    for token in extra_tokens:
        if token not in vocab:
            vocab[token] = next_id
            next_id += 1
    return vocab


def _payload(
    *,
    vocab: dict[str, int],
    merges: Sequence[str | Sequence[str]],
    pre_tokenizer: Any = BYTELEVEL,
    normalizer: Any = None,
    decoder: Any = BYTELEVEL,
    added_tokens: Sequence[dict[str, Any]] = (),
    model: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build the subset of tokenizer.json this engine consumes."""
    bpe: dict[str, Any] = {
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
    }
    if model:
        bpe.update(model)
    return {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": list(added_tokens),
        "normalizer": normalizer,
        "pre_tokenizer": pre_tokenizer,
        "post_processor": None,
        "decoder": decoder,
        "model": bpe,
    }


def _write_tokenizer(
    directory: Path,
    payload: dict[str, Any],
    config: dict[str, Any] | None = None,
) -> Tokenizer:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "tokenizer.json").write_text(
        json.dumps(payload, ensure_ascii=False), encoding="utf-8"
    )
    if config is not None:
        (directory / "tokenizer_config.json").write_text(
            json.dumps(config, ensure_ascii=False), encoding="utf-8"
        )
    return Tokenizer.from_file(directory)


def _merge_priority_tokenizer(tmp_path: Path) -> Tokenizer:
    vocab = _bytelevel_vocab(["ab", "bc", "cd", "abcd"])
    merges = ["b c", "a b", "c d", "ab cd"]
    return _write_tokenizer(tmp_path, _payload(vocab=vocab, merges=merges))


def _added_token_tokenizer(tmp_path: Path) -> Tokenizer:
    added = [
        {"id": 256, "content": "<|z|>", "special": True},
        {"id": 257, "content": "<|a|>", "special": True},
        {"id": 258, "content": "<|a|><|b|>", "special": True},
    ]
    return _write_tokenizer(
        tmp_path,
        _payload(vocab=_bytelevel_vocab(), merges=[], added_tokens=added),
    )


# ---------------------------------------------------------------------------
# Core BPE behaviour
# ---------------------------------------------------------------------------
def test_empty_text_encodes_to_no_tokens(tmp_path: Path) -> None:
    tokenizer = _merge_priority_tokenizer(tmp_path)
    assert tokenizer.encode("") == []
    assert tokenizer.decode([]) == ""
    assert tokenizer.vocab_size == 260


def test_merge_priority_beats_a_smaller_token_count(tmp_path: Path) -> None:
    tokenizer = _merge_priority_tokenizer(tmp_path)
    # Ranks: (b,c)=0, (a,b)=1, (c,d)=2, (ab,cd)=3.  Rank order merges "bc" first,
    # leaving [a, bc, d] (three tokens); merging "ab"+"cd" would have produced the
    # single token "abcd", but a lower-ranked merge must never be reordered.
    assert tokenizer.encode("abcd") == [97, 257, 100]
    assert tokenizer.decode([97, 257, 100]) == "abcd"


def test_lower_rank_merges_apply_first(tmp_path: Path) -> None:
    tokenizer = _merge_priority_tokenizer(tmp_path)
    assert tokenizer.encode("ab") == [256]
    assert tokenizer.encode("bc") == [257]
    assert tokenizer.encode("cd") == [258]
    assert tokenizer.encode("bcd") == [257, 100]


def test_pair_encoded_merges_are_accepted(tmp_path: Path) -> None:
    vocab = _bytelevel_vocab(["ab", "abc"])
    tokenizer = _write_tokenizer(
        tmp_path, _payload(vocab=vocab, merges=[["a", "b"], ["ab", "c"]])
    )
    assert tokenizer.encode("abc") == [257]
    assert tokenizer.decode([257]) == "abc"


def test_zero_mergeable_pairs_emits_one_token_per_byte(tmp_path: Path) -> None:
    tokenizer = _write_tokenizer(tmp_path, _payload(vocab=_bytelevel_vocab(), merges=[]))
    assert tokenizer.encode("abc") == [97, 98, 99]
    assert tokenizer.encode("é") == list("é".encode())
    assert tokenizer.decode(tokenizer.encode("🙂")) == "🙂"


@pytest.mark.parametrize("text", NASTY_STRINGS)
def test_utf8_roundtrip_is_byte_exact(tmp_path: Path, text: str) -> None:
    tokenizer = _merge_priority_tokenizer(tmp_path)
    ids = tokenizer.encode(text)
    assert tokenizer.decode(ids, skip_special_tokens=False) == text


def test_ignore_merges_uses_a_whole_vocabulary_token(tmp_path: Path) -> None:
    vocab = _bytelevel_vocab(["ab", "abc"])
    payload = _payload(
        vocab=vocab, merges=[["a", "b"]], model={"ignore_merges": True}
    )
    tokenizer = _write_tokenizer(tmp_path, payload)
    assert tokenizer.encode("abc") == [257]
    plain = _write_tokenizer(
        tmp_path / "plain", _payload(vocab=vocab, merges=[["a", "b"]])
    )
    assert plain.encode("abc") == [256, 99]


def test_byte_fallback_expands_unknown_characters(tmp_path: Path) -> None:
    vocab = _bytelevel_vocab()
    del vocab["a"]
    vocab["<0x61>"] = 256
    tokenizer = _write_tokenizer(
        tmp_path, _payload(vocab=vocab, merges=[], model={"byte_fallback": True})
    )
    assert tokenizer.encode("a") == [256]


def test_fuse_unk_collapses_consecutive_unknowns(tmp_path: Path) -> None:
    vocab = _bytelevel_vocab()
    del vocab["a"]
    vocab["<unk>"] = 256
    fused = _write_tokenizer(
        tmp_path,
        _payload(vocab=vocab, merges=[], model={"unk_token": "<unk>", "fuse_unk": True}),
    )
    assert fused.encode("aa") == [256]
    unfused = _write_tokenizer(
        tmp_path / "unfused",
        _payload(vocab=vocab, merges=[], model={"unk_token": "<unk>"}),
    )
    assert unfused.encode("aa") == [256, 256]


def test_unknown_symbol_without_unk_token_raises(tmp_path: Path) -> None:
    vocab = _bytelevel_vocab()
    del vocab["a"]
    tokenizer = _write_tokenizer(tmp_path, _payload(vocab=vocab, merges=[]))
    with pytest.raises(TokenizerError):
        tokenizer.encode("a")


# ---------------------------------------------------------------------------
# Added / special tokens
# ---------------------------------------------------------------------------
def test_added_tokens_are_atomic_and_longest_match_wins(tmp_path: Path) -> None:
    tokenizer = _added_token_tokenizer(tmp_path)
    assert tokenizer.encode("hi<|z|>there") == [104, 105, 256, 116, 104, 101, 114, 101]
    # "<|a|><|b|>" is one added token that starts with another added token's text.
    assert tokenizer.encode("<|a|><|b|>") == [258]
    assert tokenizer.decode([258], skip_special_tokens=False) == "<|a|><|b|>"


def test_special_tokens_are_skipped_by_decode_by_default(tmp_path: Path) -> None:
    tokenizer = _added_token_tokenizer(tmp_path)
    ids = tokenizer.encode("hi<|z|>there")
    assert tokenizer.decode(ids) == "hithere"
    assert tokenizer.decode(ids, skip_special_tokens=False) == "hi<|z|>there"
    assert tokenizer.decode(tokenizer.encode("<|z|>")) == ""


# ---------------------------------------------------------------------------
# Loading, metadata, normalizer, pre-tokenizer
# ---------------------------------------------------------------------------
def test_from_file_accepts_directory_or_file(tmp_path: Path) -> None:
    tokenizer = _merge_priority_tokenizer(tmp_path)
    by_file = Tokenizer.from_file(tmp_path / "tokenizer.json")
    assert by_file.encode("ab") == tokenizer.encode("ab")


def test_from_file_reports_missing_tokenizer_json(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        Tokenizer.from_file(tmp_path)


def test_eos_bos_pad_metadata_and_no_default_bos(tmp_path: Path) -> None:
    added = [
        {"id": 256, "content": "<|end|>", "special": True},
        {"id": 257, "content": "<|bos|>", "special": True},
        {"id": 258, "content": "<|pad|>", "special": True},
    ]
    config = {
        "eos_token": "<|end|>",
        "bos_token": "<|bos|>",
        "pad_token": "<|pad|>",
    }
    tokenizer = _write_tokenizer(
        tmp_path,
        _payload(vocab=_bytelevel_vocab(), merges=[], added_tokens=added),
        config=config,
    )
    assert tokenizer.eos_token_ids == {256}
    assert tokenizer.bos_token_id == 257
    assert tokenizer.pad_token_id == 258
    assert tokenizer.vocab_size == 259

    plain_ids = tokenizer.encode("hello")
    assert plain_ids[0] != 257  # encode() must not add BOS by default
    with_bos = tokenizer.encode("hello", add_special_tokens=True)
    assert with_bos[0] == 257
    assert with_bos[1:] == plain_ids


def test_eos_falls_back_to_chatml_end_token(tmp_path: Path) -> None:
    added = [{"id": 256, "content": "<|im_end|>", "special": True}]
    tokenizer = _write_tokenizer(
        tmp_path,
        _payload(vocab=_bytelevel_vocab(), merges=[], added_tokens=added),
    )
    assert tokenizer.eos_token_ids == {256}


def test_nfc_normalizer_is_applied_before_bpe(tmp_path: Path) -> None:
    table = bytes_to_unicode()
    nfc_token = table[0xC3] + table[0xA9]  # byte-level spelling of "é"
    vocab = _bytelevel_vocab([nfc_token])
    payload = _payload(
        vocab=vocab,
        merges=[[nfc_token[0], nfc_token[1]]],
        normalizer={"type": "NFC"},
    )
    tokenizer = _write_tokenizer(tmp_path, payload)
    assert tokenizer.encode("e\u0301") == [256]
    assert tokenizer.decode([256]) == "é"


def test_unsupported_normalizer_is_rejected(tmp_path: Path) -> None:
    payload = _payload(
        vocab=_bytelevel_vocab(), merges=[], normalizer={"type": "NFKC"}
    )
    with pytest.raises(UnsupportedTokenizerFeature):
        _write_tokenizer(tmp_path, payload)


def test_absent_pre_tokenizer_falls_back_to_gpt2_regex(tmp_path: Path) -> None:
    # A merge that would span a word boundary must not happen, proving the text was
    # split by the GPT-2 regex instead of being treated as one pre-token.
    vocab = _bytelevel_vocab(["a "])
    tokenizer = _write_tokenizer(
        tmp_path,
        _payload(vocab=vocab, merges=[["a", " "]], pre_tokenizer=None),
    )
    assert tokenizer.encode("a b") == [97, 32, 98]
    assert tokenizer.decode(tokenizer.encode("a b")) == "a b"


def test_split_regex_pre_tokenizer_translates_unicode_classes(tmp_path: Path) -> None:
    split = {
        "type": "Split",
        "pattern": {"Regex": r"\p{L}+|\p{N}|[^\s\p{L}\p{N}]+|\s+"},
        "behavior": "Isolated",
        "invert": False,
    }
    pre_tokenizer = {
        "type": "Sequence",
        "pretokenizers": [split, {**BYTELEVEL, "use_regex": False}],
    }
    vocab = _bytelevel_vocab(["12"])
    tokenizer = _write_tokenizer(
        tmp_path,
        _payload(
            vocab=vocab,
            merges=[["1", "2"]],
            pre_tokenizer=pre_tokenizer,
        ),
    )
    # The Split pattern isolates each number, so the "12" merge cannot fire.
    assert tokenizer.encode("12") == [49, 50]
    assert tokenizer.decode(tokenizer.encode("Hello 中文 12!")) == "Hello 中文 12!"

    unsplit = _write_tokenizer(
        tmp_path / "unsplit", _payload(vocab=vocab, merges=[["1", "2"]])
    )
    assert unsplit.encode("12") == [256]


def test_unsupported_model_type_is_rejected(tmp_path: Path) -> None:
    payload = _payload(vocab=_bytelevel_vocab(), merges=[])
    payload["model"]["type"] = "WordPiece"
    with pytest.raises(UnsupportedTokenizerFeature):
        _write_tokenizer(tmp_path, payload)


def test_unsupported_pre_tokenizer_is_rejected(tmp_path: Path) -> None:
    payload = _payload(
        vocab=_bytelevel_vocab(), merges=[], pre_tokenizer={"type": "Metaspace"}
    )
    with pytest.raises(UnsupportedTokenizerFeature):
        _write_tokenizer(tmp_path, payload)


def test_missing_decoder_is_inferred_from_bytelevel_pre_tokenizer(tmp_path: Path) -> None:
    tokenizer = _write_tokenizer(
        tmp_path, _payload(vocab=_bytelevel_vocab(), merges=[], decoder=None)
    )
    ids = tokenizer.encode("hello")
    assert ids == [104, 101, 108, 108, 111]
    assert tokenizer.decode(ids) == "hello"


def test_identity_decoder_joins_token_text(tmp_path: Path) -> None:
    tokens = [
        "h", "e", "l", "o", "w", "r", "d", " ",
        "he", "hel", "hell", "hello", "wo", "wor", "worl", "world",
    ]
    vocab = {token: index for index, token in enumerate(tokens)}
    merges = [
        ["h", "e"],
        ["he", "l"],
        ["hel", "l"],
        ["hell", "o"],
        ["w", "o"],
        ["wo", "r"],
        ["wor", "l"],
        ["worl", "d"],
    ]
    split = {
        "type": "Split",
        "pattern": {"Regex": r"\p{L}+|\s+"},
        "behavior": "Isolated",
        "invert": False,
    }
    tokenizer = _write_tokenizer(
        tmp_path,
        _payload(
            vocab=vocab,
            merges=merges,
            pre_tokenizer=split,
            decoder=None,
        ),
    )
    ids = tokenizer.encode("hello world")
    assert ids == [vocab["hello"], vocab[" "], vocab["world"]]
    assert tokenizer.decode(ids) == "hello world"


def test_token_to_text_decodes_a_single_token(tmp_path: Path) -> None:
    tokenizer = _added_token_tokenizer(tmp_path)
    assert tokenizer.token_to_text(104) == "h"
    assert tokenizer.token_to_text(256) == "<|z|>"
    with pytest.raises(KeyError):
        tokenizer.token_to_text(9999)


# ---------------------------------------------------------------------------
# Chat template
# ---------------------------------------------------------------------------
def test_builtin_chatml_template_shape(tmp_path: Path) -> None:
    tokenizer = _write_tokenizer(tmp_path, _payload(vocab=_bytelevel_vocab(), merges=[]))
    assert tokenizer.apply_chat_template(MESSAGES) == EXPECTED_CHATML
    assert tokenizer.apply_chat_template(MESSAGES, add_generation_prompt=False) == (
        EXPECTED_CHATML.removesuffix("<|im_start|>assistant\n")
    )


def test_chat_template_from_config_is_rendered_structurally(tmp_path: Path) -> None:
    tokenizer = _write_tokenizer(
        tmp_path,
        _payload(vocab=_bytelevel_vocab(), merges=[]),
        config={"chat_template": PLAIN_CHATML},
    )
    assert tokenizer.apply_chat_template(MESSAGES) == EXPECTED_CHATML


def test_smollm_default_system_prelude_is_rendered(tmp_path: Path) -> None:
    tokenizer = _write_tokenizer(
        tmp_path,
        _payload(vocab=_bytelevel_vocab(), merges=[]),
        config={"chat_template": SMOLLM_CHATML},
    )
    rendered = tokenizer.apply_chat_template(MESSAGES)
    assert rendered.startswith(
        "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
    )
    assert rendered.endswith("<|im_start|>assistant\n")

    # An explicit system message suppresses the default prelude.
    system_messages = [{"role": "system", "content": "Be terse."}, *MESSAGES]
    rendered_system = tokenizer.apply_chat_template(system_messages)
    assert not rendered_system.startswith("<|im_start|>system\nYou are a helpful")

    # The prelude lives inside the message loop, so it must not appear without messages.
    assert tokenizer.apply_chat_template([]) == "<|im_start|>assistant\n"


def test_unrecognised_chat_template_raises_actionable_error(tmp_path: Path) -> None:
    broken = r"{% for m in messages %}{{ m['role'] }}{% endfor %}"
    tokenizer = _write_tokenizer(
        tmp_path,
        _payload(vocab=_bytelevel_vocab(), merges=[]),
        config={"chat_template": broken},
    )
    with pytest.raises(TemplateError, match="use_builtin_chatml"):
        tokenizer.apply_chat_template(MESSAGES)
    assert tokenizer.apply_chat_template(
        MESSAGES, use_builtin_chatml=True
    ) == EXPECTED_CHATML


def test_chat_template_rejects_malformed_messages(tmp_path: Path) -> None:
    tokenizer = _write_tokenizer(tmp_path, _payload(vocab=_bytelevel_vocab(), merges=[]))
    with pytest.raises(TemplateError):
        tokenizer.apply_chat_template([{"role": "user"}])
    with pytest.raises(TemplateError):
        tokenizer.apply_chat_template("not a message list")


# ---------------------------------------------------------------------------
# Performance / cache
# ---------------------------------------------------------------------------
def test_pre_token_cache_is_bounded(tmp_path: Path) -> None:
    tokenizer = _merge_priority_tokenizer(tmp_path)
    tokenizer.max_cache = 4
    for index in range(50):
        tokenizer.encode(f"word{index} alpha beta")
    assert len(tokenizer._merge_cache) <= 4


def test_encoding_1000_characters_is_fast(tmp_path: Path) -> None:
    tokenizer = _merge_priority_tokenizer(tmp_path)
    prose = (
        "The quick brown fox jumps over the lazy dog. Pack my box with five dozen "
        "liquor jugs. How vexingly quick daft zebras jump! The five boxing wizards "
        "jump quickly. "
    ) * 8
    prose = prose[:1000]
    tokenizer.encode(prose)  # warm the merge cache
    start = time.perf_counter()
    for _ in range(5):
        tokenizer.encode(prose)
    elapsed = (time.perf_counter() - start) / 5
    assert elapsed < 0.1, f"encoding 1000 chars took {elapsed * 1000:.1f} ms"
