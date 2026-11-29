"""Tokenizer subsystem: byte-level BPE, chat templates and streaming detokenization.

The public surface is intentionally small:

* :func:`nanoinfer.tokenizer.bytes.bytes_to_unicode` /
  :func:`~nanoinfer.tokenizer.bytes.unicode_to_bytes` -- the GPT-2 byte alphabet,
* :class:`Tokenizer` -- load a Hugging Face ``tokenizer.json`` and encode/decode,
* :class:`IncrementalDetokenizer` -- UTF-8-safe token-by-token streaming,
* :class:`TemplateError` -- raised when a chat template cannot be rendered safely.
"""

from __future__ import annotations

from .bpe import (
    TemplateError,
    Tokenizer,
    TokenizerError,
    UnsupportedTokenizerFeature,
    render_chatml,
)
from .bytes import bytes_to_unicode, unicode_to_bytes
from .detokenizer import IncrementalDetokenizer

__all__ = [
    "IncrementalDetokenizer",
    "TemplateError",
    "Tokenizer",
    "TokenizerError",
    "UnsupportedTokenizerFeature",
    "bytes_to_unicode",
    "render_chatml",
    "unicode_to_bytes",
]
