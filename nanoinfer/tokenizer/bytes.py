"""The GPT-2 byte-level alphabet: a reversible byte <-> printable-character mapping.

Byte-level BPE (GPT-2, SmolLM2, Qwen2.5, Llama-3, ...) never lets the model see raw
UTF-8. Instead every one of the 256 byte values is mapped to a *printable* unicode
codepoint so that the vocabulary is plain text and never contains control characters
or invalid UTF-8. Characters whose bytes survive a ``utf-8`` -> ``latin-1`` round trip
(``!``-``~``, ``¡``-``¬``, ``®``-``ÿ``) map to themselves; the remaining 68 bytes are
renamed to codepoints 256 and above. The mapping is a bijection, so arbitrary bytes
(and therefore arbitrary UTF-8) are reconstructed exactly.

Why this module exists on its own: the table is shared by encoding (``str`` -> BPE
symbols), decoding (token strings -> bytes) and the incremental streaming
detokenizer (which must decide when a partial UTF-8 sequence is safe to emit).
Building the table involves a 256-element scan, so both directions are cached.
"""

from __future__ import annotations

_BYTE_TO_UNICODE: dict[int, str] | None = None
_UNICODE_TO_BYTE: dict[str, int] | None = None
# ``str.translate`` tables for the fast paths (character codepoint -> character).
_ENCODE_TABLE: dict[int, str] | None = None
_DECODE_TABLE: dict[int, str] | None = None


def _build_tables() -> tuple[dict[int, str], dict[str, int]]:
    """Construct the GPT-2 byte/alphabet bijection exactly as the original does."""
    visible = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    codepoints = visible[:]
    next_codepoint = 256
    for byte in range(256):
        if byte not in visible:
            visible.append(byte)
            codepoints.append(next_codepoint)
            next_codepoint += 1
    byte_to_unicode = dict(zip(visible, map(chr, codepoints), strict=True))
    unicode_to_byte = {char: byte for byte, char in byte_to_unicode.items()}
    return byte_to_unicode, unicode_to_byte


def _ensure_tables() -> None:
    """Populate the module-level caches once, including the translate speed-ups."""
    global _BYTE_TO_UNICODE, _UNICODE_TO_BYTE, _ENCODE_TABLE, _DECODE_TABLE
    if _BYTE_TO_UNICODE is not None:
        return
    _BYTE_TO_UNICODE, _UNICODE_TO_BYTE = _build_tables()
    # A utf-8 encoded string decoded as latin-1 has exactly one character per byte, so
    # feeding that through a codepoint-keyed translate table is the fast encoding path.
    _ENCODE_TABLE = dict(_BYTE_TO_UNICODE)
    _DECODE_TABLE = {ord(char): chr(byte) for byte, char in _BYTE_TO_UNICODE.items()}


def bytes_to_unicode() -> dict[int, str]:
    """Return the GPT-2 ``byte -> printable character`` table (cached).

    The returned dict is shared; callers must treat it as read-only.
    """
    _ensure_tables()
    assert _BYTE_TO_UNICODE is not None
    return _BYTE_TO_UNICODE


def unicode_to_bytes() -> dict[str, int]:
    """Return the inverse table, ``printable character -> byte`` (cached)."""
    _ensure_tables()
    assert _UNICODE_TO_BYTE is not None
    return _UNICODE_TO_BYTE


def encode_bytelevel(text: str) -> str:
    """Map ``text`` to its byte-level alphabet form (UTF-8, one symbol per byte).

    This is the transformation a ``ByteLevel`` pre-tokenizer applies to every
    pre-token before BPE runs: ``" hello"`` becomes ``"Ġhello"``.
    """
    _ensure_tables()
    assert _ENCODE_TABLE is not None
    return text.encode("utf-8").decode("latin-1").translate(_ENCODE_TABLE)


def decode_bytelevel(token: str) -> bytes:
    """Invert :func:`encode_bytelevel`, returning the raw bytes a token stands for.

    A single token is *not* guaranteed to contain a whole UTF-8 sequence -- BPE may
    have split a multi-byte character across tokens -- so callers must concatenate
    the bytes of consecutive tokens before attempting a UTF-8 decode.
    """
    _ensure_tables()
    assert _DECODE_TABLE is not None and _UNICODE_TO_BYTE is not None
    mapped = token.translate(_DECODE_TABLE)
    try:
        return mapped.encode("latin-1")
    except UnicodeEncodeError:
        # A token containing characters outside the byte alphabet cannot come from
        # real byte-level BPE; decode it defensively rather than crashing.
        out = bytearray()
        for char in token:
            byte = _UNICODE_TO_BYTE.get(char)
            if byte is None:
                out.extend(char.encode("utf-8"))
            else:
                out.append(byte)
        return bytes(out)
