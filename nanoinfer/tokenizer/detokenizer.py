"""Streaming detokenization that never corrupts multi-byte UTF-8 characters.

A generated token is a *byte* token: it may hold only one third of a CJK character
or the first two bytes of an emoji. Naively decoding each token on arrival produces
``U+FFFD`` replacement characters in the streamed output -- a real, visible bug in
many serving stacks. This module keeps a :class:`codecs.IncrementalDecoder`, which
buffers an incomplete trailing UTF-8 sequence until the remaining bytes arrive, so
``feed`` only ever returns text that is already safe to display.

Special tokens are dropped (mirroring ``Tokenizer.decode``'s default), while
non-special added tokens are emitted as their literal content.
"""

from __future__ import annotations

import codecs
from collections.abc import Sequence

from .bpe import Tokenizer


class IncrementalDetokenizer:
    """Turn a growing list of token ids into a safe, monotonically growing string."""

    def __init__(self, tokenizer: Tokenizer) -> None:
        self._tokenizer = tokenizer
        # ``errors="replace"`` only fires for genuinely invalid bytes; an *incomplete*
        # trailing sequence is buffered internally while ``final=False``.
        self._decoder = codecs.getincrementaldecoder("utf-8")("replace")
        self._chunks: list[str] = []

    @property
    def text(self) -> str:
        """Everything safely emitted so far (incomplete trailing bytes excluded)."""
        return "".join(self._chunks)

    def feed(self, token_ids: Sequence[int]) -> str:
        """Consume more token ids and return only the newly safe text."""
        if not token_ids:
            return ""
        produced: list[str] = []
        tokenizer = self._tokenizer
        for raw_id in token_ids:
            token_id = int(raw_id)
            if tokenizer.is_special_token(token_id):
                continue
            content = tokenizer.added_token_content(token_id)
            if content is not None:
                # A literal (non-special) added token interrupts the byte stream.
                produced.append(self._flush())
                produced.append(content)
                continue
            try:
                raw = tokenizer.token_to_bytes(token_id)
            except KeyError:
                # Unknown ids carry no text; skip them like Tokenizer.decode does.
                continue
            produced.append(self._decoder.decode(raw, final=False))
        new_text = "".join(produced)
        if new_text:
            self._chunks.append(new_text)
        return new_text

    def flush(self) -> str:
        """Finalise the stream, releasing bytes held for a now-truncated character."""
        text = self._flush()
        if text:
            self._chunks.append(text)
        return text

    def _flush(self) -> str:
        """Flush the incremental decoder (replacement characters appear if truncated)."""
        text = self._decoder.decode(b"", final=True)
        self._decoder.reset()
        return text
