"""A from-scratch Hugging Face ``tokenizer.json`` reader and byte-level BPE engine.

The engine deliberately mirrors the data model of the ``tokenizers`` library without
depending on it:

* a ``normalizer`` (``null`` or ``NFC``) runs first,
* a ``pre_tokenizer`` chain (``Sequence`` of ``ByteLevel`` / ``Split`` / ``Digits``)
  turns text into pre-tokens,
* the ``BPE`` model merges each pre-token using rank-ordered merge rules,
* ``added_tokens`` (special tokens such as ``<|im_start|>``) are matched atomically
  *before* normalization/BPE,
* the ``decoder`` turns token strings back into bytes, which we UTF-8 decode at the
  very end so that a character split across several tokens still round-trips.

Only the byte-level BPE family is targeted (GPT-2, SmolLM2, Qwen2.5, Llama-3): the
LLama/SentencePiece "Metaspace" family and WordPiece are rejected with a clear error
rather than silently mis-tokenized.

Design choices worth knowing about:

* **No BOS by default.** ``encode`` never adds special tokens unless
  ``add_special_tokens=True``; generation code wants the raw prompt bytes.
* **Byte-level BPE is Unicode-exact.** The default GPT-2 pre-tokenizer split is
  implemented against :mod:`unicodedata` categories rather than a translated regex,
  because Python's :mod:`re` has no ``\\p{L}``; custom ``Split`` patterns fall back to
  documented ASCII/Unicode-range approximations.
* **Per-pre-token memoisation.** Real text reuses the same dozen subwords endlessly,
  so every pre-token's merge result is cached in a bounded LRU dict.
"""

from __future__ import annotations

import json
import re
import unicodedata
from collections import OrderedDict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .bytes import decode_bytelevel, encode_bytelevel

#: Default ceiling on the per-pre-token BPE cache. Big enough for several books of
#: unique subwords, small enough that the memory cost is negligible.
DEFAULT_MAX_CACHE = 20_000

#: The GPT-2 pre-tokenizer regex, in Hugging Face's ``\\p{..}`` spelling. Used when a
#: tokenizer.json omits its ``pre_tokenizer``; the engine evaluates the same split
#: directly with :mod:`unicodedata` instead of translating it for :mod:`re`.
GPT2_PRETOKENIZE_REGEX = (
    r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"
)

_EOS_FALLBACK_CONTENTS = ("<|im_end|>", "<|endoftext|>", "</s>", "<|eot_id|>", "<|end_of_text|>")


class TokenizerError(ValueError):
    """Base class for tokenizer parsing and encoding failures."""


class TemplateError(TokenizerError):
    """The chat template is malformed or uses a Jinja shape we do not support."""


class UnsupportedTokenizerFeature(TokenizerError):
    """The tokenizer.json requests a feature outside the byte-level BPE subset."""


# ---------------------------------------------------------------------------
# Unicode character classes
# ---------------------------------------------------------------------------
def _is_letter(char: str) -> bool:
    """``True`` for ``\\p{L}`` (any Unicode letter category)."""
    return unicodedata.category(char).startswith("L")


def _is_number(char: str) -> bool:
    """``True`` for ``\\p{N}`` (any Unicode number category)."""
    return unicodedata.category(char).startswith("N")


def _consume_while(text: str, start: int, predicate: Callable[[str], bool]) -> int:
    """Advance from ``start`` while ``predicate`` holds, returning the stop index."""
    index = start
    length = len(text)
    while index < length and predicate(text[index]):
        index += 1
    return index


def _consume_other(text: str, start: int) -> int:
    """Consume the GPT-2 "other" run: no whitespace, no letters, no numbers."""
    return _consume_while(
        text, start, lambda char: not char.isspace() and not _is_letter(char) and not _is_number(char)
    )


_CONTRACTIONS = ("'s", "'t", "'re", "'ve", "'m", "'ll", "'d")
_WHITESPACE_PREDICATE = str.isspace


def _gpt2_split(text: str) -> list[str]:
    """Split ``text`` exactly like the GPT-2 pre-tokenizer regex would.

    Implemented by hand (instead of via :mod:`re`) so ``\\p{L}`` / ``\\p{N}`` use real
    Unicode categories. Semantics are those of::

        's|'t|'re|'ve|'m|'ll|'d| ?\\p{L}+| ?\\p{N}+| ?[^\\s\\p{L}\\p{N}]+|\\s+(?!\\S)|\\s+

    The ``\\s+(?!\\S)`` branch leaves the final whitespace character of a run for the
    following ``\\s+`` match when more text follows, exactly like the regex would.
    """
    pieces: list[str] = []
    index = 0
    length = len(text)
    while index < length:
        char = text[index]
        if char == "'":
            for suffix in _CONTRACTIONS:
                if text.startswith(suffix, index):
                    pieces.append(suffix)
                    index += len(suffix)
                    break
            else:
                end = _consume_other(text, index + 1)
                pieces.append(text[index:end])
                index = end
            continue
        if char == " " and index + 1 < length:
            following = text[index + 1]
            if _is_letter(following):
                end = _consume_while(text, index + 2, _is_letter)
                pieces.append(text[index:end])
                index = end
                continue
            if _is_number(following):
                end = _consume_while(text, index + 2, _is_number)
                pieces.append(text[index:end])
                index = end
                continue
            if not following.isspace():
                end = _consume_other(text, index + 1)
                pieces.append(text[index:end])
                index = end
                continue
        if _is_letter(char):
            end = _consume_while(text, index + 1, _is_letter)
        elif _is_number(char):
            end = _consume_while(text, index + 1, _is_number)
        elif not char.isspace():
            end = _consume_other(text, index + 1)
        else:
            end = _consume_while(text, index + 1, _WHITESPACE_PREDICATE)
            if end < length and end - index >= 2:
                end -= 1
        pieces.append(text[index:end])
        index = end
    return pieces


# ---------------------------------------------------------------------------
# Translating \p{..} classes in custom Split patterns
# ---------------------------------------------------------------------------
# Python's re has no Unicode property classes. The table below maps the classes used
# by GPT-2/Qwen-style patterns to approximations: exact where Python supports it
# ([^\W\d_] is a good \p{L}), Unicode-range based otherwise. The second element is
# the fragment used *inside* an existing character class, where alternatives such as
# [^\W\d_] cannot be nested -- there we accept \w / ranges as an approximation.
_UNICODE_CLASSES: dict[str, tuple[str, str]] = {
    "L": (r"[^\W\d_]", r"\w"),
    "Lu": (r"[A-Z\u00c0-\u00d6\u00d8-\u00de]", r"A-Z\u00c0-\u00d6\u00d8-\u00de"),
    "Ll": (r"[a-z\u00df-\u00f6\u00f8-\u00ff]", r"a-z\u00df-\u00f6\u00f8-\u00ff"),
    "M": (
        r"[\u0300-\u036f\u1ab0-\u1aff\u1dc0-\u1dff\u20d0-\u20ff\ufe20-\ufe2f]",
        r"\u0300-\u036f\u1ab0-\u1aff\u1dc0-\u1dff\u20d0-\u20ff\ufe20-\ufe2f",
    ),
    "N": (r"\d", r"\d"),
    "P": (
        r"[!-/:-@\[-`{-~\u00a1-\u00bf\u2010-\u2027\u2030-\u205e\u3001-\u303f\uff01-\uff65]",
        r"!-/:-@\[-`{-~\u00a1-\u00bf\u2010-\u2027\u2030-\u205e\u3001-\u303f\uff01-\uff65",
    ),
    "S": (
        r"[$+<=>^`|~\u00a2-\u00a9\u00ac\u00ae-\u00b1\u00d7\u00f7\u20a0-\u20bf\u2190-\u21ff\u2200-\u22ff]",
        r"$+<=>^`|~\u00a2-\u00a9\u00ac\u00ae-\u00b1\u00d7\u00f7\u20a0-\u20bf\u2190-\u21ff\u2200-\u22ff",
    ),
}


def translate_unicode_classes(pattern: str) -> str:
    """Rewrite ``\\p{L}``-style escapes into Python-:mod:`re`-compatible syntax.

    Character-class nesting is tracked so an escape inside ``[...]`` expands to a bare
    fragment while a standalone escape expands to a full class. Two shapes get special
    treatment:

    * ``[^...\\p{L}...\\p{N}...]`` (the GPT-2/Qwen "other" class) is rewritten as
      ``(?:[^...\\w...]|_)``. Since Python's ``\\w`` is exactly letters + numbers +
      underscore, that is an *exact* translation, including the underscore, which a
      naive ``[^\\s\\w]`` would wrongly exclude.
    * Everything else falls back to the documented approximations in
      :data:`_UNICODE_CLASSES` (e.g. ``\\p{Lu}`` -> ``A-Z`` plus Latin-1 ranges).

    Negative properties (``\\P{..}``) and unknown property names raise
    :class:`UnsupportedTokenizerFeature` instead of producing wrong tokenization.
    """
    return _translate_pattern(pattern, in_class=False)


def _translate_pattern(pattern: str, *, in_class: bool) -> str:
    """One pass of :func:`translate_unicode_classes`; ``in_class`` is recursive state."""
    out: list[str] = []
    index = 0
    length = len(pattern)
    while index < length:
        char = pattern[index]
        if char == "\\":
            if pattern.startswith("\\P{", index):
                name = _property_name(pattern, index)
                raise UnsupportedTokenizerFeature(
                    f"negative unicode property \\P{{{name}}} is not supported; "
                    "rewrite the pattern with an explicit negated class"
                )
            if pattern.startswith("\\p{", index):
                name = _property_name(pattern, index)
                entry = _UNICODE_CLASSES.get(name)
                if entry is None:
                    raise UnsupportedTokenizerFeature(
                        f"unsupported unicode property \\p{{{name}}}; supported: "
                        f"{', '.join(sorted(_UNICODE_CLASSES))}"
                    )
                out.append(entry[1] if in_class else entry[0])
                index = pattern.index("}", index) + 1
                continue
            # Keep any other escape (\\s, \\d, \\n, \\\\, ...) untouched.
            out.append(pattern[index : index + 2])
            index += 2
            continue
        if char == "[" and not in_class:
            class_end = _find_class_end(pattern, index)
            body = pattern[index + 1 : class_end]
            if _is_letter_number_negation(body):
                inner = _translate_pattern(body[1:], in_class=True)
                out.append(f"(?:[^{inner}]|_)")
                index = class_end + 1
                continue
            in_class = True
            out.append(char)
            index += 1
            if index < length and pattern[index] == "^":
                out.append("^")
                index += 1
            if index < length and pattern[index] == "]":
                out.append("\\]")
                index += 1
            continue
        if char == "]" and in_class:
            in_class = False
            out.append(char)
            index += 1
            continue
        out.append(char)
        index += 1
    return "".join(out)


def _find_class_end(pattern: str, start: int) -> int:
    """Return the index of the ``]`` closing the character class opened at ``start``."""
    index = start + 1
    if index < len(pattern) and pattern[index] == "^":
        index += 1
    if index < len(pattern) and pattern[index] == "]":
        index += 1
    while index < len(pattern):
        char = pattern[index]
        if char == "\\":
            index += 2
            continue
        if char == "]":
            return index
        index += 1
    raise UnsupportedTokenizerFeature(f"unterminated character class in pattern {pattern!r}")


def _is_letter_number_negation(body: str) -> bool:
    """Whether a negated class excludes *all* letters and numbers (plus no underscore).

    ``[^\\s\\p{L}\\p{N}]`` is exactly ``(?:[^\\s\\w]|_)`` in Python; the rewrite is only
    valid when ``\\p{L}`` (any letter) and ``\\p{N}`` (any number) both appear, no
    ``_`` is already excluded, and nothing else pulls extra word characters in.
    """
    if not body.startswith("^"):
        return False
    inner = body[1:]
    if "\\p{L}" not in inner or "\\p{N}" not in inner:
        return False
    if "\\w" in inner or "\\W" in inner:
        return False
    index = 0
    while index < len(inner):
        if inner[index] == "\\":
            index += 2
            continue
        if inner[index] == "_":
            return False
        index += 1
    return True


def _property_name(pattern: str, index: int) -> str:
    """Extract the ``name`` out of ``\\p{name}`` at ``index``."""
    close = pattern.find("}", index)
    if close == -1:
        raise UnsupportedTokenizerFeature(f"unterminated unicode property in pattern {pattern!r}")
    return pattern[index + 3 : close]


# ---------------------------------------------------------------------------
# Normalizer / pre-tokenizer construction
# ---------------------------------------------------------------------------
def _identity(text: str) -> str:
    """The normalizer used when tokenizer.json says ``"normalizer": null``."""
    return text


def _nfc(text: str) -> str:
    """Canonical composition, the only Unicode normalization we support."""
    return unicodedata.normalize("NFC", text)


def _build_normalizer(spec: Any) -> Callable[[str], str]:
    """Compile the ``normalizer`` section into a ``str -> str`` callable."""
    if spec is None:
        return _identity
    if not isinstance(spec, dict):
        raise UnsupportedTokenizerFeature(f"malformed normalizer: {spec!r}")
    kind = spec.get("type")
    if kind == "NFC":
        return _nfc
    if kind == "Sequence":
        stages = spec.get("normalizers")
        if not isinstance(stages, list):
            raise UnsupportedTokenizerFeature("normalizer Sequence is missing 'normalizers'")
        compiled = [_build_normalizer(stage) for stage in stages]

        def run_sequence(text: str) -> str:
            for stage in compiled:
                text = stage(text)
            return text

        return run_sequence
    raise UnsupportedTokenizerFeature(
        f"unsupported normalizer {kind!r}; only null, NFC and Sequence of NFC are supported"
    )


_Pretokenizer = Callable[[list[str]], list[str]]


def _compose_pretokenizers(stages: Sequence[_Pretokenizer]) -> _Pretokenizer:
    """Chain pre-tokenizer stages: each maps a list of chunks to a finer list."""

    def run(pieces: list[str]) -> list[str]:
        for stage in stages:
            next_pieces: list[str] = []
            for piece in pieces:
                next_pieces.extend(stage([piece]))
            pieces = next_pieces
        return pieces

    return run


def _build_bytelevel(add_prefix_space: bool, use_regex: bool) -> _Pretokenizer:
    """Compile a ``ByteLevel`` stage: GPT-2 split, then UTF-8 -> byte alphabet."""

    def run(pieces: list[str]) -> list[str]:
        out: list[str] = []
        for piece in pieces:
            text = piece
            if add_prefix_space and not text.startswith(" "):
                text = " " + text
            for chunk in _gpt2_split(text) if use_regex else [text]:
                if chunk:
                    out.append(encode_bytelevel(chunk))
        return out

    return run


def _split_pieces(text: str, pattern: re.Pattern[str], behavior: str) -> list[str]:
    """Apply one ``Split`` stage to a single chunk."""
    pieces: list[str] = []
    last = 0
    for match in pattern.finditer(text):
        start, end = match.span()
        if start > last:
            pieces.append(text[last:start])
        if behavior == "Isolated" and end > start:
            pieces.append(match.group())
        last = end
    if last < len(text):
        pieces.append(text[last:])
    return [piece for piece in pieces if piece]


def _build_split(spec: Mapping[str, Any]) -> _Pretokenizer:
    """Compile a ``Split`` stage with a ``Regex`` pattern."""
    pattern_spec = spec.get("pattern")
    if not isinstance(pattern_spec, dict) or not isinstance(pattern_spec.get("Regex"), str):
        raise UnsupportedTokenizerFeature(
            "Split pre_tokenizer needs a {'Regex': '...'} pattern; "
            f"got {pattern_spec!r}"
        )
    if spec.get("invert"):
        raise UnsupportedTokenizerFeature("Split pre_tokenizer with invert=true is not supported")
    behavior = spec.get("behavior", "Removed")
    if behavior not in {"Removed", "Isolated"}:
        raise UnsupportedTokenizerFeature(
            f"unsupported Split behavior {behavior!r}; use 'Removed' or 'Isolated'"
        )
    try:
        compiled = re.compile(translate_unicode_classes(pattern_spec["Regex"]))
    except re.error as exc:
        raise UnsupportedTokenizerFeature(
            f"Split pattern {pattern_spec['Regex']!r} is not valid Python regex: {exc}"
        ) from exc

    def run(pieces: list[str]) -> list[str]:
        out: list[str] = []
        for piece in pieces:
            out.extend(_split_pieces(piece, compiled, behavior))
        return out

    return run


def _build_digits(individual_digits: bool) -> _Pretokenizer:
    """Compile a ``Digits`` stage (SmolLM2 splits every digit into its own chunk)."""

    def run(pieces: list[str]) -> list[str]:
        out: list[str] = []
        for piece in pieces:
            buffer: list[str] = []
            buffer_is_number: bool | None = None
            for char in piece:
                is_number = _is_number(char)
                if individual_digits and is_number:
                    if buffer:
                        out.append("".join(buffer))
                        buffer = []
                        buffer_is_number = None
                    out.append(char)
                    continue
                if buffer and is_number != buffer_is_number:
                    out.append("".join(buffer))
                    buffer = []
                    buffer_is_number = None
                buffer.append(char)
                buffer_is_number = is_number
            if buffer:
                out.append("".join(buffer))
        return out

    return run


def _build_pretokenizer(spec: Any) -> tuple[_Pretokenizer, bool]:
    """Compile the ``pre_tokenizer`` section, reporting whether it is byte-level."""
    if spec is None:
        return _build_bytelevel(add_prefix_space=False, use_regex=True), True
    if not isinstance(spec, dict):
        raise UnsupportedTokenizerFeature(f"malformed pre_tokenizer: {spec!r}")
    kind = spec.get("type")
    if kind == "ByteLevel":
        return (
            _build_bytelevel(
                add_prefix_space=bool(spec.get("add_prefix_space", False)),
                use_regex=bool(spec.get("use_regex", True)),
            ),
            True,
        )
    if kind == "Split":
        return _build_split(spec), False
    if kind == "Digits":
        return _build_digits(bool(spec.get("individual_digits", True))), False
    if kind == "Sequence":
        stages = spec.get("pretokenizers")
        if not isinstance(stages, list):
            raise UnsupportedTokenizerFeature("pre_tokenizer Sequence is missing 'pretokenizers'")
        compiled: list[_Pretokenizer] = []
        uses_bytelevel = False
        for stage in stages:
            stage_fn, stage_bytelevel = _build_pretokenizer(stage)
            compiled.append(stage_fn)
            uses_bytelevel = uses_bytelevel or stage_bytelevel
        return _compose_pretokenizers(compiled), uses_bytelevel
    raise UnsupportedTokenizerFeature(
        f"unsupported pre_tokenizer {kind!r}; supported: ByteLevel, Split, Digits, Sequence"
    )


# ---------------------------------------------------------------------------
# Added tokens (special tokens matched before BPE)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class AddedToken:
    """One entry of ``tokenizer.json``'s ``added_tokens`` list."""

    id: int
    content: str
    special: bool = False
    lstrip: bool = False
    rstrip: bool = False
    single_word: bool = False


class _TrieNode:
    """A character trie node used for longest-match added-token scanning."""

    __slots__ = ("children", "token")

    def __init__(self) -> None:
        self.children: dict[str, _TrieNode] = {}
        self.token: AddedToken | None = None


def _build_added_trie(tokens: Sequence[AddedToken]) -> _TrieNode:
    """Build a trie over all added-token contents."""
    root = _TrieNode()
    for token in tokens:
        node = root
        for char in token.content:
            node = node.children.setdefault(char, _TrieNode())
        node.token = token
    return root


# ---------------------------------------------------------------------------
# Chat template rendering
# ---------------------------------------------------------------------------
_TEMPLATE_TAG = re.compile(r"\{\{.*?\}\}|\{%.*?%\}", re.DOTALL)
_FOR_STATEMENT = re.compile(r"for\s+([A-Za-z_]\w*)\s+in\s+messages")
_STRING_ESCAPES = {
    "n": "\n",
    "t": "\t",
    "r": "\r",
    "0": "\0",
    "b": "\b",
    "f": "\f",
    "\\": "\\",
    "'": "'",
    '"': '"',
    "/": "/",
}


@dataclass(frozen=True)
class _TemplateSpec:
    """The structural pieces of a recognised ChatML Jinja template."""

    loop_var: str
    loop_body: tuple[tuple[str, str], ...]
    prelude: tuple[tuple[str, str], ...] | None
    generation_prompt: tuple[tuple[str, str], ...] | None


def _tokenize_template(template: str) -> list[tuple[str, str]]:
    """Split a Jinja template into ``text`` / ``expr`` / ``stmt`` parts.

    Whitespace control markers (``{%-``, ``-%}``, ``{{-``, ``-}}``) are applied while
    splitting, so the result is already trimmed the way Jinja would render it.
    """
    parts: list[tuple[str, str]] = []
    position = 0
    pending_lstrip = False
    for match in _TEMPLATE_TAG.finditer(template):
        literal = template[position : match.start()]
        if pending_lstrip:
            literal = literal.lstrip()
            pending_lstrip = False
        if literal:
            parts.append(("text", literal))
        raw = match.group(0)
        kind = "expr" if raw.startswith("{{") else "stmt"
        inner = raw[2:-2].strip()
        if inner.startswith("-"):
            inner = inner[1:].lstrip()
            if parts and parts[-1][0] == "text":
                parts[-1] = ("text", parts[-1][1].rstrip())
        if inner.endswith("-"):
            inner = inner[:-1].rstrip()
            pending_lstrip = True
        parts.append((kind, inner))
        position = match.end()
    literal = template[position:]
    if pending_lstrip:
        literal = literal.lstrip()
    if literal:
        parts.append(("text", literal))
    return parts


def _statement_head(statement: str) -> str:
    """Return the first word of a Jinja statement, e.g. ``for`` or ``endif``."""
    words = statement.split(None, 1)
    return words[0] if words else ""


def _find_block_end(parts: Sequence[tuple[str, str]], start: int) -> int:
    """Find the closing ``endif``/``endfor`` matching the block opened at ``start``."""
    opener = _statement_head(parts[start][1])
    closer = "endif" if opener == "if" else "endfor"
    depth = 1
    for index in range(start + 1, len(parts)):
        kind, value = parts[index]
        if kind != "stmt":
            continue
        head = _statement_head(value)
        if head in {"if", "for"}:
            depth += 1
        elif head in {"endif", "endfor"}:
            depth -= 1
            if depth == 0:
                if head != closer:
                    raise TemplateError(
                        f"chat_template closes a {{% {opener} %}} block with {{% {value} %}}"
                    )
                return index
        elif head in {"else", "elif"}:
            raise TemplateError(
                "chat_template uses conditional branches inside a loop; only the plain "
                "ChatML shape is supported"
            )
    raise TemplateError(f"chat_template has an unclosed {{% {opener} %}} block")


def _is_generation_condition(condition: str) -> bool:
    """``{% if add_generation_prompt %}`` (ignoring whitespace)."""
    return re.sub(r"\s+", "", condition) == "add_generation_prompt"


def _is_default_system_condition(condition: str) -> bool:
    """Match ``loop.first and messages[0]['role'] != 'system'``-style conditions."""
    compact = re.sub(r"\s+", "", condition)
    return "messages[0]" in compact and "system" in compact and "!=" in compact


def _parse_string_literal(raw: str) -> str:
    """Decode a Jinja/Python string literal that may contain literal newlines."""
    if len(raw) < 2 or raw[0] not in "'\"" or raw[-1] != raw[0]:
        raise TemplateError(f"unsupported template expression term {raw!r}")
    body = raw[1:-1]
    out: list[str] = []
    index = 0
    while index < len(body):
        char = body[index]
        if char != "\\":
            out.append(char)
            index += 1
            continue
        if index + 1 >= len(body):
            raise TemplateError(f"dangling escape in template string literal {raw!r}")
        escaped = body[index + 1]
        if escaped == "u" and index + 6 <= len(body):
            try:
                out.append(chr(int(body[index + 2 : index + 6], 16)))
            except ValueError as exc:
                raise TemplateError(f"bad \\u escape in template literal {raw!r}") from exc
            index += 6
            continue
        out.append(_STRING_ESCAPES.get(escaped, escaped))
        index += 2
    return "".join(out)


def _split_concat_terms(expression: str) -> list[str]:
    """Split a Jinja string-concatenation expression on top-level ``+`` / ``~``."""
    terms: list[str] = []
    buffer: list[str] = []
    quote: str | None = None
    escaped = False
    for char in expression:
        if quote is not None:
            buffer.append(char)
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == quote:
                quote = None
            continue
        if char in "'\"":
            quote = char
            buffer.append(char)
        elif char in "+~":
            terms.append("".join(buffer))
            buffer = []
        else:
            buffer.append(char)
    if quote is not None:
        raise TemplateError(f"unterminated string literal in template expression {expression!r}")
    terms.append("".join(buffer))
    return terms


def _message_field(term: str, loop_var: str) -> str | None:
    """Map ``message['role']`` / ``message.role`` to ``"role"`` (same for content)."""
    for field in ("role", "content"):
        if term in (
            f"{loop_var}['{field}']",
            f'{loop_var}["{field}"]',
            f"{loop_var}.{field}",
        ):
            return field
    return None


def _eval_concat_expression(
    expression: str, loop_var: str, message: Mapping[str, str] | None
) -> str:
    """Evaluate the small subset of Jinja expressions ChatML templates use."""
    rendered: list[str] = []
    for raw_term in _split_concat_terms(expression):
        term = raw_term.strip()
        if not term:
            raise TemplateError(f"empty term in template expression {expression!r}")
        if term[0] in "'\"":
            rendered.append(_parse_string_literal(term))
            continue
        field = _message_field(term, loop_var)
        if field is not None:
            if message is None:
                raise TemplateError(
                    f"chat_template references {term} outside the message loop; "
                    "only static system-prelude text is supported there"
                )
            rendered.append(message[field])
            continue
        raise TemplateError(f"unsupported template expression term {term!r}")
    return "".join(rendered)


def _render_parts(
    parts: Sequence[tuple[str, str]], loop_var: str, message: Mapping[str, str] | None
) -> str:
    """Render text/expression parts, substituting message fields when present."""
    rendered: list[str] = []
    for kind, value in parts:
        if kind == "text":
            rendered.append(value)
        elif kind == "expr":
            rendered.append(_eval_concat_expression(value, loop_var, message))
        else:
            raise TemplateError(f"unexpected Jinja statement {value!r} inside a template block")
    return "".join(rendered)


def _reject_nested_statements(parts: Sequence[tuple[str, str]], where: str) -> None:
    """Require a block body to be pure literals/expressions (no nested Jinja logic)."""
    for kind, value in parts:
        if kind == "stmt":
            raise TemplateError(
                f"chat_template has nested Jinja logic ({value!r}) in the {where}; "
                "only the plain ChatML shape is supported"
            )


def _body_references_message(parts: Sequence[tuple[str, str]], loop_var: str) -> bool:
    """Check that a loop body actually interpolates the message role and content."""
    role_terms = (f"{loop_var}['role']", f'{loop_var}["role"]', f"{loop_var}.role")
    content_terms = (
        f"{loop_var}['content']",
        f'{loop_var}["content"]',
        f"{loop_var}.content",
    )
    has_role = False
    has_content = False
    for kind, value in parts:
        if kind != "expr":
            continue
        has_role = has_role or any(term in value for term in role_terms)
        has_content = has_content or any(term in value for term in content_terms)
    return has_role and has_content


def _parse_chatml_template(template: str) -> _TemplateSpec:
    """Recognise the ChatML template shape and extract its configurable parts.

    Supported: an optional default-system prelude guarded by
    ``loop.first and messages[0]['role'] != 'system'``, exactly one
    ``for message in messages`` loop with literal/expression body, and an optional
    ``if add_generation_prompt`` block. Anything else raises :class:`TemplateError`
    rather than being approximated.
    """
    if "<|im_start|>" not in template or "<|im_end|>" not in template:
        raise TemplateError(
            "chat_template does not mention <|im_start|>/<|im_end|>, so it is not a "
            "recognisable ChatML template"
        )
    parts = _tokenize_template(template)
    index = 0
    total = len(parts)

    def skip_whitespace(position: int) -> int:
        while position < total and parts[position][0] == "text" and not parts[position][1].strip():
            position += 1
        return position

    index = skip_whitespace(index)
    prelude: tuple[tuple[str, str], ...] | None = None
    if index < total and parts[index][0] == "stmt" and _statement_head(parts[index][1]) == "if":
        condition = parts[index][1][2:].strip()
        if _is_generation_condition(condition):
            raise TemplateError(
                "chat_template starts with an add_generation_prompt block; "
                "only the plain ChatML shape is supported"
            )
        if not _is_default_system_condition(condition):
            raise TemplateError(
                f"chat_template has an unsupported leading condition {condition!r}; "
                "only the ChatML default-system prelude is supported"
            )
        end = _find_block_end(parts, index)
        prelude = tuple(parts[index + 1 : end])
        _reject_nested_statements(prelude, "system prelude")
        index = skip_whitespace(end + 1)

    if index >= total or parts[index][0] != "stmt":
        raise TemplateError(
            "chat_template has no '{% for message in messages %}' loop, so it is not a "
            "recognisable ChatML template"
        )
    match = _FOR_STATEMENT.fullmatch(parts[index][1])
    if match is None:
        raise TemplateError(
            f"chat_template loop {parts[index][1]!r} is not the supported "
            "'for message in messages' form"
        )
    loop_var = match.group(1)
    loop_start = index
    end = _find_block_end(parts, loop_start)
    loop_body = tuple(parts[loop_start + 1 : end])
    if loop_body and loop_body[0][0] == "stmt" and _statement_head(loop_body[0][1]) == "if":
        # SmolLM2 puts the default-system prelude *inside* the loop, guarded by
        # ``loop.first``. Rendering it once before the first message is equivalent.
        condition = loop_body[0][1][2:].strip()
        if not _is_default_system_condition(condition):
            raise TemplateError(
                f"chat_template loop starts with an unsupported condition "
                f"{condition!r}; only the ChatML default-system prelude is supported"
            )
        if prelude is not None:
            raise TemplateError("chat_template declares the system prelude twice")
        if_end = _find_block_end(parts, loop_start + 1)
        prelude = tuple(parts[loop_start + 2 : if_end])
        _reject_nested_statements(prelude, "system prelude")
        loop_body = tuple(parts[if_end + 1 : end])
    _reject_nested_statements(loop_body, "message loop")
    if not _body_references_message(loop_body, loop_var):
        raise TemplateError(
            "chat_template loop does not interpolate the message role and content; "
            "only the plain ChatML shape is supported"
        )
    index = skip_whitespace(end + 1)

    generation_prompt: tuple[tuple[str, str], ...] | None = None
    if index < total and parts[index][0] == "stmt" and _statement_head(parts[index][1]) == "if":
        condition = parts[index][1][2:].strip()
        if not _is_generation_condition(condition):
            raise TemplateError(
                f"chat_template has an unsupported trailing condition {condition!r}; "
                "only '{% if add_generation_prompt %}' is supported"
            )
        end = _find_block_end(parts, index)
        generation_prompt = tuple(parts[index + 1 : end])
        _reject_nested_statements(generation_prompt, "generation prompt")
        index = skip_whitespace(end + 1)

    if index != total:
        raise TemplateError(
            "chat_template contains content after the ChatML loop; "
            "only the plain ChatML shape is supported"
        )
    return _TemplateSpec(
        loop_var=loop_var,
        loop_body=loop_body,
        prelude=prelude,
        generation_prompt=generation_prompt,
    )


def render_chatml(messages: Sequence[Mapping[str, str]], add_generation_prompt: bool = True) -> str:
    """Render the built-in ChatML prompt used by SmolLM2/Qwen2.5-Instruct.

    This is the fallback used when a tokenizer has no recognisable Jinja template.
    """
    chunks = [
        f"<|im_start|>{message['role']}\n{message['content']}<|im_end|>\n" for message in messages
    ]
    if add_generation_prompt:
        chunks.append("<|im_start|>assistant\n")
    return "".join(chunks)


# ---------------------------------------------------------------------------
# Tokenizer
# ---------------------------------------------------------------------------
class Tokenizer:
    """A byte-level BPE tokenizer loaded from a Hugging Face ``tokenizer.json``.

    Instances are immutable after construction except for the bounded BPE cache, so
    they can be shared by the scheduler and by concurrent incremental detokenizers.
    """

    def __init__(
        self,
        *,
        vocab: Mapping[str, int],
        merges: Mapping[tuple[str, str], int],
        pretokenize: _Pretokenizer,
        normalize: Callable[[str], str],
        added_tokens: Sequence[AddedToken] = (),
        decoder_kind: str = "bytelevel",
        special_token_ids: Sequence[int] = (),
        unk_token: str | None = None,
        byte_fallback: bool = False,
        ignore_merges: bool = False,
        fuse_unk: bool = False,
        continuing_subword_prefix: str = "",
        end_of_word_suffix: str = "",
        bos_token_id: int | None = None,
        eos_token_ids: Sequence[int] = (),
        pad_token_id: int | None = None,
        chat_template: str | None = None,
        max_cache: int = DEFAULT_MAX_CACHE,
    ) -> None:
        if decoder_kind not in {"bytelevel", "identity"}:
            raise UnsupportedTokenizerFeature(f"unsupported decoder kind {decoder_kind!r}")
        if max_cache < 1:
            raise ValueError("max_cache must be positive")
        self._vocab: dict[str, int] = {str(token): int(token_id) for token, token_id in vocab.items()}
        self._merges: dict[tuple[str, str], int] = dict(merges)
        self._pretokenize = pretokenize
        self._normalize = normalize
        self._byte_fallback = bool(byte_fallback)
        self._ignore_merges = bool(ignore_merges)
        self._fuse_unk = bool(fuse_unk)
        self._continuing_subword_prefix = continuing_subword_prefix
        self._end_of_word_suffix = end_of_word_suffix
        self._unk_id: int | None = self._vocab.get(unk_token) if unk_token is not None else None
        self._decoder_kind = decoder_kind
        self._chat_template = chat_template
        self._bos_token_id = bos_token_id
        self._pad_token_id = pad_token_id
        self._eos_token_ids: frozenset[int] = frozenset(int(token_id) for token_id in eos_token_ids)
        self._added_by_id: dict[int, AddedToken] = {
            token.id: token for token in added_tokens
        }
        self._special_ids: frozenset[int] = frozenset(
            int(token_id) for token_id in special_token_ids
        )
        id_to_token = {token_id: token for token, token_id in self._vocab.items()}
        for token in added_tokens:
            id_to_token[token.id] = token.content
        self._id_to_token = id_to_token
        self._vocab_size = max(id_to_token) + 1 if id_to_token else 0
        self._added_trie = _build_added_trie(added_tokens)
        self._merge_cache: OrderedDict[str, tuple[int, ...]] = OrderedDict()
        self.max_cache = max_cache

    # -- construction -----------------------------------------------------
    @classmethod
    def from_file(cls, path: str | Path) -> Tokenizer:
        """Load a tokenizer from ``tokenizer.json`` (or a directory containing it).

        ``tokenizer_config.json`` in the same directory, when present, supplies the
        chat template, BOS/EOS/PAD ids and any added-token metadata missing from
        ``tokenizer.json``.
        """
        candidate = Path(path)
        if candidate.is_dir():
            tokenizer_path = candidate / "tokenizer.json"
            config_path = candidate / "tokenizer_config.json"
        else:
            tokenizer_path = candidate
            config_path = candidate.parent / "tokenizer_config.json"
        if not tokenizer_path.is_file():
            raise FileNotFoundError(
                f"no tokenizer.json at {tokenizer_path}; pass either the file or its directory"
            )
        try:
            payload = json.loads(tokenizer_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise TokenizerError(f"{tokenizer_path} is not valid JSON: {exc}") from exc
        if not isinstance(payload, dict):
            raise TokenizerError(f"{tokenizer_path} must contain a JSON object")
        config: dict[str, Any] = {}
        if config_path.is_file():
            try:
                loaded = json.loads(config_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError as exc:
                raise TokenizerError(f"{config_path} is not valid JSON: {exc}") from exc
            if isinstance(loaded, dict):
                config = loaded
        return cls._from_payload(payload, config)

    @classmethod
    def _from_payload(cls, payload: Mapping[str, Any], config: Mapping[str, Any]) -> Tokenizer:
        """Build a tokenizer from already-parsed JSON documents."""
        model = payload.get("model")
        if not isinstance(model, dict):
            raise TokenizerError("tokenizer.json has no 'model' object")
        model_type = model.get("type")
        if model_type != "BPE":
            raise UnsupportedTokenizerFeature(
                f"only byte-level BPE models are supported (tokenizer.json declares "
                f"{model_type!r}); this engine can not load WordPiece/Unigram tokenizers"
            )
        raw_vocab = model.get("vocab")
        if not isinstance(raw_vocab, dict):
            raise TokenizerError("tokenizer.json BPE model has no 'vocab' object")
        try:
            vocab = {str(token): int(token_id) for token, token_id in raw_vocab.items()}
        except (TypeError, ValueError) as exc:
            raise TokenizerError("BPE vocab ids must be integers") from exc

        merges = _parse_merges(model.get("merges"))
        normalize = _build_normalizer(payload.get("normalizer"))
        pretokenize_stage, uses_bytelevel = _build_pretokenizer(payload.get("pre_tokenizer"))

        def pretokenize(text: str) -> list[str]:
            return pretokenize_stage([text])

        decoder_kind = _decoder_kind(payload.get("decoder"), uses_bytelevel)
        added_tokens = _parse_added_tokens(payload, config)
        content_to_id: dict[str, int] = {token: token_id for token, token_id in vocab.items()}
        for token in added_tokens:
            content_to_id[token.content] = token.id
        special_ids = {token.id for token in added_tokens if token.special}
        extra_special = config.get("additional_special_tokens")
        if isinstance(extra_special, list):
            for content in extra_special:
                if isinstance(content, str) and content in content_to_id:
                    special_ids.add(content_to_id[content])
        eos_ids = _resolve_eos_ids(config, content_to_id)
        return cls(
            vocab=vocab,
            merges=merges,
            pretokenize=pretokenize,
            normalize=normalize,
            added_tokens=added_tokens,
            decoder_kind=decoder_kind,
            special_token_ids=sorted(special_ids),
            unk_token=model.get("unk_token") if isinstance(model.get("unk_token"), str) else None,
            byte_fallback=bool(model.get("byte_fallback", False)),
            ignore_merges=bool(model.get("ignore_merges", False)),
            fuse_unk=bool(model.get("fuse_unk", False)),
            continuing_subword_prefix=model.get("continuing_subword_prefix") or "",
            end_of_word_suffix=model.get("end_of_word_suffix") or "",
            bos_token_id=_resolve_token_id(config.get("bos_token"), content_to_id),
            eos_token_ids=sorted(eos_ids),
            pad_token_id=_resolve_token_id(config.get("pad_token"), content_to_id),
            chat_template=_extract_chat_template(config),
        )

    # -- metadata ---------------------------------------------------------
    @property
    def vocab_size(self) -> int:
        """One past the largest token id, i.e. the embedding table height."""
        return self._vocab_size

    @property
    def eos_token_ids(self) -> set[int]:
        """All ids that should stop generation (a copy; mutation is not supported)."""
        return set(self._eos_token_ids)

    @property
    def bos_token_id(self) -> int | None:
        """BOS id from tokenizer_config.json, if any."""
        return self._bos_token_id

    @property
    def pad_token_id(self) -> int | None:
        """PAD id from tokenizer_config.json, if any."""
        return self._pad_token_id

    @property
    def unk_token_id(self) -> int | None:
        """UNK id declared by the BPE model, if any."""
        return self._unk_id

    def is_special_token(self, token_id: int) -> bool:
        """Whether ``token_id`` is an added token flagged ``special``."""
        return int(token_id) in self._special_ids

    def added_token_content(self, token_id: int) -> str | None:
        """The literal content of an added token, or ``None`` for regular vocab tokens."""
        token = self._added_by_id.get(int(token_id))
        return token.content if token is not None else None

    # -- encoding ---------------------------------------------------------
    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        """Encode ``text`` to token ids.

        Added/special tokens are recognised atomically anywhere in the text. No BOS
        token is added unless ``add_special_tokens=True`` and the tokenizer config
        defines one (generation prompts want the raw text).
        """
        if not isinstance(text, str):
            raise TypeError(f"encode() expects str, got {type(text).__name__}")
        ids: list[int] = []
        for token_id, segment in self._split_added_tokens(text):
            if token_id is not None:
                ids.append(token_id)
                continue
            normalized = self._normalize(segment)
            if not normalized:
                continue
            for piece in self._pretokenize(normalized):
                ids.extend(self._encode_pretoken(piece))
        if (
            add_special_tokens
            and self._bos_token_id is not None
            and (not ids or ids[0] != self._bos_token_id)
        ):
            ids.insert(0, self._bos_token_id)
        return ids

    def _split_added_tokens(self, text: str) -> list[tuple[int | None, str]]:
        """Split ``text`` into ``(added_token_id, "")`` and ``(None, plain_text)`` runs."""
        segments: list[tuple[int | None, str]] = []
        index = 0
        segment_start = 0
        length = len(text)
        while index < length:
            if text[index] not in self._added_trie.children:
                index += 1
                continue
            match = self._match_added_token(text, index)
            if match is None:
                index += 1
                continue
            token, end = match
            segment = text[segment_start:index]
            if token.lstrip:
                segment = segment.rstrip()
            if segment:
                segments.append((None, segment))
            segments.append((token.id, ""))
            index = end
            if token.rstrip:
                while index < length and text[index].isspace():
                    index += 1
            segment_start = index
        if segment_start < length:
            segments.append((None, text[segment_start:]))
        return segments

    def _match_added_token(self, text: str, start: int) -> tuple[AddedToken, int] | None:
        """Longest added-token match at ``start``, honouring ``single_word``."""
        node = self._added_trie
        matches: list[tuple[AddedToken, int]] = []
        index = start
        length = len(text)
        while index < length:
            node = node.children.get(text[index])
            if node is None:
                break
            index += 1
            if node.token is not None:
                matches.append((node.token, index))
        for token, end in reversed(matches):
            if token.single_word:
                before = text[start - 1] if start > 0 else ""
                after = text[end] if end < length else ""
                if before.isalnum() or after.isalnum():
                    continue
            return token, end
        return None

    def _encode_pretoken(self, piece: str) -> list[int]:
        """BPE one pre-token, memoising the result in a bounded LRU dict."""
        cached = self._merge_cache.get(piece)
        if cached is not None:
            self._merge_cache.move_to_end(piece)
            return list(cached)
        ids = self._bpe(piece)
        self._merge_cache[piece] = tuple(ids)
        self._merge_cache.move_to_end(piece)
        while len(self._merge_cache) > self.max_cache:
            self._merge_cache.popitem(last=False)
        return ids

    def _bpe(self, piece: str) -> list[int]:
        """Merge one pre-token into symbols and map them to ids."""
        if not piece:
            return []
        if self._ignore_merges:
            direct = self._vocab.get(piece)
            if direct is not None:
                return [direct]
        symbols = self._initial_symbols(piece)
        merges = self._merges
        while len(symbols) > 1:
            best_rank: int | None = None
            best_pair: tuple[str, str] | None = None
            for position in range(len(symbols) - 1):
                rank = merges.get((symbols[position], symbols[position + 1]))
                if rank is not None and (best_rank is None or rank < best_rank):
                    best_rank = rank
                    best_pair = (symbols[position], symbols[position + 1])
            if best_pair is None:
                break
            symbols = _merge_symbols(symbols, best_pair)
        return self._symbols_to_ids(symbols)

    def _initial_symbols(self, piece: str) -> list[str]:
        """Split a pre-token into BPE symbols, applying prefix/suffix and byte fallback."""
        symbols = list(piece)
        if self._continuing_subword_prefix and len(symbols) > 1:
            prefix = self._continuing_subword_prefix
            symbols = [symbols[0]] + [prefix + symbol for symbol in symbols[1:]]
        if self._end_of_word_suffix:
            symbols[-1] = symbols[-1] + self._end_of_word_suffix
        if not self._byte_fallback:
            return symbols
        expanded: list[str] = []
        for symbol in symbols:
            if symbol in self._vocab:
                expanded.append(symbol)
                continue
            for byte in symbol.encode("utf-8"):
                fallback = f"<0x{byte:02X}>"
                expanded.append(fallback if fallback in self._vocab else symbol)
        return expanded

    def _symbols_to_ids(self, symbols: Sequence[str]) -> list[int]:
        """Map final BPE symbols to ids, resolving unknown symbols and fusing unk runs."""
        ids: list[int] = []
        for symbol in symbols:
            token_id = self._vocab.get(symbol)
            if token_id is not None:
                ids.append(token_id)
                continue
            if self._byte_fallback:
                for byte in symbol.encode("utf-8"):
                    fallback_id = self._vocab.get(f"<0x{byte:02X}>")
                    if fallback_id is not None:
                        ids.append(fallback_id)
                    elif self._unk_id is not None:
                        ids.append(self._unk_id)
                    else:
                        raise TokenizerError(
                            f"byte fallback token <0x{byte:02X}> is missing from the vocab"
                        )
                continue
            if self._unk_id is not None:
                ids.append(self._unk_id)
                continue
            raise TokenizerError(
                f"token {symbol!r} is not in the vocabulary and the model has no unk_token"
            )
        if self._fuse_unk and self._unk_id is not None:
            fused: list[int] = []
            for token_id in ids:
                if token_id == self._unk_id and fused and fused[-1] == self._unk_id:
                    continue
                fused.append(token_id)
            ids = fused
        return ids

    # -- decoding ---------------------------------------------------------
    def decode(self, ids: Sequence[int], skip_special_tokens: bool = True) -> str:
        """Decode token ids back to text.

        Consecutive byte-level tokens have their bytes concatenated *before* the UTF-8
        decode, so a character split across several tokens is reconstructed exactly.
        With ``skip_special_tokens`` added special tokens vanish; otherwise their
        literal content is emitted.
        """
        parts: list[str] = []
        buffered = bytearray()
        for raw_id in ids:
            token_id = int(raw_id)
            if skip_special_tokens and token_id in self._special_ids:
                continue
            token = self._id_to_token.get(token_id)
            if token is None:
                continue
            added = self._added_by_id.get(token_id)
            if added is not None:
                if buffered:
                    parts.append(bytes(buffered).decode("utf-8", "replace"))
                    buffered.clear()
                parts.append(added.content)
                continue
            if self._decoder_kind == "bytelevel":
                buffered.extend(decode_bytelevel(token))
            else:
                if buffered:
                    parts.append(bytes(buffered).decode("utf-8", "replace"))
                    buffered.clear()
                parts.append(token)
        if buffered:
            parts.append(bytes(buffered).decode("utf-8", "replace"))
        return "".join(parts)

    def token_to_bytes(self, token_id: int) -> bytes:
        """Raw bytes behind one vocabulary token (UTF-8 decoding is the caller's job)."""
        token_id = int(token_id)
        token = self._id_to_token.get(token_id)
        if token is None:
            raise KeyError(f"token id {token_id} is not in the vocabulary")
        added = self._added_by_id.get(token_id)
        if added is not None:
            return added.content.encode("utf-8")
        if self._decoder_kind == "bytelevel":
            return decode_bytelevel(token)
        return token.encode("utf-8")

    def token_to_text(self, token_id: int) -> str:
        """Best-effort text for a single token (a partial UTF-8 byte becomes U+FFFD)."""
        token_id = int(token_id)
        token = self._id_to_token.get(token_id)
        if token is None:
            raise KeyError(f"token id {token_id} is not in the vocabulary")
        added = self._added_by_id.get(token_id)
        if added is not None:
            return added.content
        return self.token_to_bytes(token_id).decode("utf-8", "replace")

    # -- chat template ----------------------------------------------------
    def apply_chat_template(
        self,
        messages: Sequence[Mapping[str, str]],
        add_generation_prompt: bool = True,
        *,
        use_builtin_chatml: bool = False,
    ) -> str:
        """Render a ChatML prompt for ``messages``.

        Uses the tokenizer's own ``chat_template`` when it is a recognisable ChatML
        Jinja template (SmolLM2/Qwen2.5-Instruct style), otherwise the built-in
        renderer. Unrecognisable templates raise :class:`TemplateError`; callers that
        want the built-in behaviour regardless can pass ``use_builtin_chatml=True``.
        """
        prepared = _validate_chat_messages(messages)
        if use_builtin_chatml or not self._chat_template:
            return render_chatml(prepared, add_generation_prompt)
        try:
            spec = _parse_chatml_template(self._chat_template)
        except TemplateError as exc:
            raise TemplateError(
                f"{exc}. The tokenizer's chat_template is not a supported ChatML shape; "
                "call apply_chat_template(..., use_builtin_chatml=True) to use "
                "nanoinfer's built-in ChatML renderer."
            ) from exc
        chunks: list[str] = []
        # The prelude is guarded by ``loop.first`` in the Jinja template, so it only
        # exists once there is at least one message (and the first is not a system one).
        if spec.prelude is not None and prepared and prepared[0]["role"] != "system":
            chunks.append(_render_parts(spec.prelude, spec.loop_var, None))
        for message in prepared:
            chunks.append(_render_parts(spec.loop_body, spec.loop_var, message))
        if add_generation_prompt and spec.generation_prompt is not None:
            chunks.append(_render_parts(spec.generation_prompt, spec.loop_var, None))
        return "".join(chunks)


def _merge_symbols(symbols: Sequence[str], pair: tuple[str, str]) -> list[str]:
    """Merge every non-overlapping occurrence of ``pair`` (run to run)."""
    left, right = pair
    merged = left + right
    out: list[str] = []
    index = 0
    length = len(symbols)
    while index < length:
        if index + 1 < length and symbols[index] == left and symbols[index + 1] == right:
            out.append(merged)
            index += 2
        else:
            out.append(symbols[index])
            index += 1
    return out


def _parse_merges(raw: Any) -> dict[tuple[str, str], int]:
    """Parse ``model.merges`` in either the string or the pair encoding."""
    if raw is None:
        return {}
    if not isinstance(raw, list):
        raise TokenizerError("BPE model 'merges' must be a list")
    merges: dict[tuple[str, str], int] = {}
    for rank, entry in enumerate(raw):
        if isinstance(entry, str):
            left, separator, right = entry.partition(" ")
            if not separator:
                raise TokenizerError(
                    f"merge {entry!r} must be a 'left right' string or a two-element list"
                )
        elif isinstance(entry, (list, tuple)) and len(entry) == 2:
            left, right = entry
            if not isinstance(left, str) or not isinstance(right, str):
                raise TokenizerError(f"merge #{rank} must contain two strings, got {entry!r}")
        else:
            raise TokenizerError(
                f"merge #{rank} must be a 'left right' string or a two-element list, got {entry!r}"
            )
        merges[(left, right)] = rank
    return merges


def _decoder_kind(spec: Any, uses_bytelevel: bool) -> str:
    """Classify the ``decoder`` section; only byte-level and identity are supported."""
    if spec is None:
        return "bytelevel" if uses_bytelevel else "identity"
    if not isinstance(spec, dict):
        raise UnsupportedTokenizerFeature(f"malformed decoder: {spec!r}")
    kind = spec.get("type")
    if kind == "ByteLevel":
        return "bytelevel"
    if kind == "Sequence":
        decoders = spec.get("decoders")
        if isinstance(decoders, list) and any(
            isinstance(decoder, dict) and decoder.get("type") == "ByteLevel" for decoder in decoders
        ):
            return "bytelevel"
    raise UnsupportedTokenizerFeature(
        f"unsupported decoder {kind!r}; only ByteLevel (and its absence) is supported"
    )


def _parse_added_tokens(
    payload: Mapping[str, Any], config: Mapping[str, Any]
) -> list[AddedToken]:
    """Combine added tokens from tokenizer.json with config-only metadata."""
    entries: dict[int, AddedToken] = {}
    raw_tokens = payload.get("added_tokens") or []
    if not isinstance(raw_tokens, list):
        raise TokenizerError("'added_tokens' must be a list")
    for entry in raw_tokens:
        if not isinstance(entry, dict):
            raise TokenizerError(f"added token entry must be an object, got {entry!r}")
        content = entry.get("content")
        if not isinstance(content, str) or not content:
            raise TokenizerError(f"added token needs a non-empty 'content' string: {entry!r}")
        try:
            token_id = int(entry["id"])
        except (KeyError, TypeError, ValueError) as exc:
            raise TokenizerError(f"added token {content!r} has an invalid id") from exc
        entries[token_id] = AddedToken(
            id=token_id,
            content=content,
            special=bool(entry.get("special", False)),
            lstrip=bool(entry.get("lstrip", False)),
            rstrip=bool(entry.get("rstrip", False)),
            single_word=bool(entry.get("single_word", False)),
        )
    config_decoder = config.get("added_tokens_decoder")
    if isinstance(config_decoder, dict):
        for raw_id, metadata in config_decoder.items():
            if not isinstance(metadata, dict):
                continue
            content = metadata.get("content")
            if not isinstance(content, str) or not content:
                continue
            try:
                token_id = int(raw_id)
            except (TypeError, ValueError):
                continue
            if token_id in entries:
                continue
            entries[token_id] = AddedToken(
                id=token_id,
                content=content,
                special=bool(metadata.get("special", False)),
                lstrip=bool(metadata.get("lstrip", False)),
                rstrip=bool(metadata.get("rstrip", False)),
                single_word=bool(metadata.get("single_word", False)),
            )
    return list(entries.values())


def _as_token_string(value: Any) -> str | None:
    """Normalize a tokenizer_config token reference (string or object) to its content."""
    if isinstance(value, str):
        return value
    if isinstance(value, dict) and isinstance(value.get("content"), str):
        return value["content"]
    return None


def _resolve_token_id(value: Any, content_to_id: Mapping[str, int]) -> int | None:
    """Resolve a tokenizer_config token reference to an id."""
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    content = _as_token_string(value)
    return content_to_id.get(content) if content is not None else None


def _resolve_eos_ids(config: Mapping[str, Any], content_to_id: Mapping[str, int]) -> set[int]:
    """Collect EOS ids from config, falling back to well-known ChatML end tokens."""
    eos_ids: set[int] = set()
    for key in ("eos_token", "eos_token_id"):
        value = config.get(key)
        values = value if isinstance(value, list) else [value]
        for item in values:
            token_id = _resolve_token_id(item, content_to_id)
            if token_id is not None:
                eos_ids.add(token_id)
    if not eos_ids:
        for content in _EOS_FALLBACK_CONTENTS:
            token_id = content_to_id.get(content)
            if token_id is not None:
                eos_ids.add(token_id)
    return eos_ids


def _extract_chat_template(config: Mapping[str, Any]) -> str | None:
    """Pull a chat template out of tokenizer_config.json (string, list or mapping)."""
    value = config.get("chat_template")
    if isinstance(value, str) and value.strip():
        return value
    if isinstance(value, list):
        for item in value:
            if isinstance(item, dict) and isinstance(item.get("template"), str):
                return item["template"]
    if isinstance(value, dict):
        default = value.get("default")
        if isinstance(default, str) and default.strip():
            return default
    return None


def _validate_chat_messages(
    messages: Sequence[Mapping[str, str]],
) -> list[dict[str, str]]:
    """Validate the public chat-message shape and copy the fields we use."""
    if isinstance(messages, (str, bytes)):
        raise TemplateError("messages must be a sequence of {'role', 'content'} mappings")
    prepared: list[dict[str, str]] = []
    for message in messages:
        if not isinstance(message, Mapping):
            raise TemplateError(f"chat message must be a mapping, got {type(message).__name__}")
        role = message.get("role")
        content = message.get("content")
        if not isinstance(role, str) or not isinstance(content, str):
            raise TemplateError(
                "each chat message needs string 'role' and 'content' fields"
            )
        prepared.append({"role": role, "content": content})
    return prepared
