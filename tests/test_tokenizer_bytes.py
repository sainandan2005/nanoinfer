"""Tests for the GPT-2 byte-level alphabet.

The mapping is the foundation of byte-level BPE: if it is not a bijection, arbitrary
UTF-8 text cannot round-trip through the tokenizer. These tests pin the exact GPT-2
conventions (visible Latin-1 maps to itself, everything else moves above U+0100) and
the caching contract.
"""

from __future__ import annotations

import pytest

from nanoinfer.tokenizer.bytes import (
    bytes_to_unicode,
    decode_bytelevel,
    encode_bytelevel,
    unicode_to_bytes,
)


def test_table_covers_every_byte_bijectively() -> None:
    table = bytes_to_unicode()
    assert set(table) == set(range(256))
    assert len(set(table.values())) == 256
    inverse = unicode_to_bytes()
    assert len(inverse) == 256
    for byte, char in table.items():
        assert inverse[char] == byte


def test_visible_ranges_map_to_themselves() -> None:
    table = bytes_to_unicode()
    for byte in range(ord("!"), ord("~") + 1):
        assert table[byte] == chr(byte)
    for byte in range(0xA1, 0xAC + 1):
        assert table[byte] == chr(byte)
    for byte in range(0xAE, 0xFF + 1):
        assert table[byte] == chr(byte)


def test_invisible_bytes_move_above_0x100() -> None:
    table = bytes_to_unicode()
    # Space and newline are the classic GPT-2 tokens "Ġ" and "Ċ".
    assert table[0x20] == "\u0120"
    assert table[0x0A] == "\u010a"
    hidden = [char for byte, char in table.items() if byte not in _visible_bytes()]
    assert len(hidden) == 68
    assert all(ord(char) >= 256 for char in hidden)


def _visible_bytes() -> set[int]:
    return (
        set(range(ord("!"), ord("~") + 1))
        | set(range(0xA1, 0xAC + 1))
        | set(range(0xAE, 0xFF + 1))
    )


def test_both_lookup_tables_are_cached() -> None:
    assert bytes_to_unicode() is bytes_to_unicode()
    assert unicode_to_bytes() is unicode_to_bytes()
    assert unicode_to_bytes() is not bytes_to_unicode()


@pytest.mark.parametrize(
    "text",
    [
        "",
        "hello world",
        "emoji 😀🎉",
        "CJK 中文",
        "combining e\u0301",
        "\n\t\r\x00",
        "astral 𝕳𝖊𝖑𝖑𝖔",
    ],
)
def test_bytelevel_text_roundtrips_to_the_same_utf8_bytes(text: str) -> None:
    symbols = encode_bytelevel(text)
    assert all(ord(char) <= 0x143 for char in symbols)
    assert decode_bytelevel(symbols) == text.encode("utf-8")


def test_every_byte_is_recoverable_from_its_token_string() -> None:
    table = bytes_to_unicode()
    joined = "".join(table[byte] for byte in range(256))
    assert decode_bytelevel(joined) == bytes(range(256))
