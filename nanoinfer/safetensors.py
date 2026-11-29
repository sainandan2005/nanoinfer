"""A from-scratch reader for the ``safetensors`` file format.

Why not depend on the ``safetensors`` package? nanoinfer's whole premise is that a
model can be served with nothing but NumPy, so the checkpoint reader is part of
the engine rather than a binary build dependency. The format is small enough to
implement honestly:

    [ 8-byte little-endian u64 header length ][ JSON header ][ raw tensor bytes ]

Offsets inside the header are relative to the start of the *data buffer* (the
bytes after the header), not the file. Tensors may be laid out in any order; the
header is the only source of truth.

Design choices worth knowing about:

* The data buffer is memory-mapped and ``get()`` hands out zero-copy, read-only
  views, so opening a 500 MB checkpoint costs no extra RAM until a copy is asked
  for. The trade-off is that a view is only valid while the mapping is alive.
* ``BF16`` is not a NumPy dtype. bfloat16 is literally the top 16 bits of an
  fp32, so the reader shifts the stored bits left by 16 and reinterprets them as
  ``float32``. That conversion is exact (bf16 -> fp32 is lossless) and is the
  reason this module exists instead of a two-line ``np.frombuffer`` wrapper.
* The format is checked aggressively. A truncated download or a header written by
  a buggy converter is far more common than a mysterious inference bug, and a
  one-line "tensor X overlaps tensor Y" saves hours of debugging silence.
"""

from __future__ import annotations

import contextlib
import json
import math
import mmap
import struct
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from types import TracebackType
from typing import Any

import numpy as np

__all__ = [
    "SafeTensorsFile",
    "SafetensorsError",
    "TensorInfo",
    "load_safetensors_dir",
    "read_safetensors",
]

_HEADER_SIZE_BYTES = 8
"""Bytes occupied by the little-endian u64 that stores the JSON header length."""

_METADATA_KEY = "__metadata__"

_SINGLE_FILE_NAME = "model.safetensors"
_INDEX_FILE_NAME = "model.safetensors.index.json"

_STORAGE_DTYPES: dict[str, np.dtype[Any]] = {
    "F64": np.dtype("<f8"),
    "F32": np.dtype("<f4"),
    "F16": np.dtype("<f2"),
    # bfloat16 has no NumPy dtype: store the bits as uint16 and decode explicitly.
    "BF16": np.dtype("<u2"),
    "I64": np.dtype("<i8"),
    "I32": np.dtype("<i4"),
    "I16": np.dtype("<i2"),
    "I8": np.dtype("i1"),
    "U8": np.dtype("u1"),
    "BOOL": np.dtype("?"),
}


class SafetensorsError(ValueError):
    """Raised when a file is not a well-formed safetensors container."""


@dataclass(frozen=True)
class TensorInfo:
    """What the header declares about one tensor.

    ``start``/``end`` are byte offsets relative to the data buffer, matching the
    on-disk header. They are kept (rather than collapsed into ``nbytes``) because
    callers debugging a file want to see the exact slice the reader used.
    """

    name: str
    dtype: str
    shape: tuple[int, ...]
    start: int
    end: int
    nbytes: int
    n_elements: int


def _bf16_to_float32(raw: np.ndarray) -> np.ndarray:
    """Decode bfloat16 bit patterns stored in a uint16 array to float32.

    bf16 is the upper half of an fp32 (1 sign bit, 8 exponent bits, 7 mantissa
    bits), so widening is a left shift by 16 with the low bits zero-filled. Doing
    it on the integer representation rather than through multiplication keeps
    denormals, infinities and NaNs bit-exact.
    """
    wide = raw.astype(np.uint32, copy=True)
    np.left_shift(wide, np.uint32(16), out=wide)
    return wide.view(np.float32)


def _preview(names: Iterable[str], limit: int = 6) -> str:
    """Render a short, deterministic sample of names for error messages."""
    ordered = sorted(names)
    shown = ", ".join(ordered[:limit])
    if len(ordered) > limit:
        shown += f", ... (+{len(ordered) - limit} more)"
    return shown


class SafeTensorsFile:
    """Random-access reader over a memory-mapped safetensors file.

    The object owns an ``mmap`` of the whole file plus a parsed, validated header.
    ``get(..., copy=False)`` returns a read-only NumPy view into the mapping; such
    a view keeps the mapping alive, so ``close()`` only unmaps once the last view
    is garbage collected. Copies (``copy=True`` or the eager helpers) are
    independent, writable, C-contiguous arrays and may safely outlive the reader.

    Example:
        >>> with SafeTensorsFile("model.safetensors") as reader:  # doctest: +SKIP
        ...     q = reader.get("model.layers.0.self_attn.q_proj.weight", copy=True)
    """

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        if not self.path.is_file():
            raise SafetensorsError(f"safetensors file not found: {self.path}")
        self._file_size = self.path.stat().st_size
        if self._file_size < _HEADER_SIZE_BYTES:
            raise SafetensorsError(
                f"{self.path.name} is {self._file_size} bytes; a safetensors file needs at "
                f"least {_HEADER_SIZE_BYTES} bytes for the header length"
            )
        self._file = self.path.open("rb")
        try:
            self._mmap: mmap.mmap | None = mmap.mmap(
                self._file.fileno(), 0, access=mmap.ACCESS_READ
            )
        except OSError as exc:
            self._file.close()
            raise SafetensorsError(f"cannot memory-map {self.path}: {exc}") from exc
        self._infos: dict[str, TensorInfo] = {}
        self._meta: dict[str, str] = {}
        self._data_offset = _HEADER_SIZE_BYTES
        self._data_bytes = 0
        try:
            self._infos, self._meta = self._parse_header()
        except BaseException:
            # Never leak a mapping when validation rejects the file.
            self.close()
            raise

    # -- header parsing -------------------------------------------------------
    @property
    def _buffer(self) -> mmap.mmap:
        if self._mmap is None:
            raise SafetensorsError(f"{self.path.name} is closed; no data can be read")
        return self._mmap

    def _parse_header(self) -> tuple[dict[str, TensorInfo], dict[str, str]]:
        buffer = self._buffer
        (header_len,) = struct.unpack("<Q", buffer[:_HEADER_SIZE_BYTES])
        if _HEADER_SIZE_BYTES + header_len > self._file_size:
            raise SafetensorsError(
                f"{self.path.name}: header length {header_len} does not fit in a "
                f"{self._file_size}-byte file (file is truncated?)"
            )
        self._data_offset = _HEADER_SIZE_BYTES + header_len
        self._data_bytes = self._file_size - self._data_offset

        # Writers pad the header with spaces to an 8-byte boundary; tolerate NULs
        # too so a slightly sloppy converter still loads.
        raw_header = bytes(buffer[_HEADER_SIZE_BYTES : self._data_offset])
        raw_header = raw_header.strip(b" \x00\t\r\n")
        try:
            payload = json.loads(raw_header.decode("utf-8"))
        except UnicodeDecodeError as exc:
            raise SafetensorsError(f"{self.path.name}: header is not valid UTF-8: {exc}") from exc
        except json.JSONDecodeError as exc:
            raise SafetensorsError(
                f"{self.path.name}: header is not valid JSON ({exc.msg} at byte {exc.pos})"
            ) from exc
        if not isinstance(payload, dict):
            raise SafetensorsError(
                f"{self.path.name}: header JSON must be an object mapping tensor names to "
                f"metadata, found {type(payload).__name__}"
            )

        metadata = self._parse_metadata(payload.get(_METADATA_KEY))
        infos: dict[str, TensorInfo] = {}
        for name, spec in payload.items():
            if name == _METADATA_KEY:
                continue
            infos[name] = self._parse_tensor(name, spec, self._data_bytes)
        self._check_disjoint(infos)
        return infos, metadata

    def _parse_metadata(self, raw: Any) -> dict[str, str]:
        if raw is None:
            return {}
        if not isinstance(raw, dict):
            raise SafetensorsError(
                f"{self.path.name}: '__metadata__' must be a JSON object, found "
                f"{type(raw).__name__}"
            )
        for key, value in raw.items():
            if not isinstance(key, str) or not isinstance(value, str):
                raise SafetensorsError(
                    f"{self.path.name}: '__metadata__' must map strings to strings, found "
                    f"{key!r}: {value!r}"
                )
        return dict(raw)

    def _parse_tensor(self, name: str, spec: Any, buffer_len: int) -> TensorInfo:
        if not isinstance(spec, dict):
            raise SafetensorsError(
                f"{self.path.name}: tensor {name!r} header entry must be a JSON object, "
                f"found {type(spec).__name__}"
            )
        for required in ("dtype", "shape", "data_offsets"):
            if required not in spec:
                raise SafetensorsError(
                    f"{self.path.name}: tensor {name!r} is missing required key {required!r}"
                )

        dtype = spec["dtype"]
        if not isinstance(dtype, str) or dtype not in _STORAGE_DTYPES:
            raise SafetensorsError(
                f"{self.path.name}: tensor {name!r} has unsupported dtype {dtype!r}; "
                f"supported dtypes: {', '.join(sorted(_STORAGE_DTYPES))}"
            )

        raw_shape = spec["shape"]
        if not isinstance(raw_shape, (list, tuple)):
            raise SafetensorsError(
                f"{self.path.name}: tensor {name!r} 'shape' must be a list of integers, "
                f"found {raw_shape!r}"
            )
        shape: list[int] = []
        for dim in raw_shape:
            if isinstance(dim, bool) or not isinstance(dim, int) or dim < 0:
                raise SafetensorsError(
                    f"{self.path.name}: tensor {name!r} 'shape' must contain non-negative "
                    f"integers, found {raw_shape!r}"
                )
            shape.append(int(dim))
        n_elements = math.prod(shape)
        if n_elements == 0:
            raise SafetensorsError(
                f"{self.path.name}: tensor {name!r} has zero elements (shape "
                f"{tuple(shape)}); zero-sized tensors are not supported"
            )

        offsets = spec["data_offsets"]
        if (
            not isinstance(offsets, (list, tuple))
            or len(offsets) != 2
            or any(isinstance(value, bool) or not isinstance(value, int) for value in offsets)
        ):
            raise SafetensorsError(
                f"{self.path.name}: tensor {name!r} 'data_offsets' must be a [start, end] "
                f"pair of integers, found {offsets!r}"
            )
        start, end = int(offsets[0]), int(offsets[1])
        if start < 0 or end < start:
            raise SafetensorsError(
                f"{self.path.name}: tensor {name!r} has invalid data_offsets {offsets!r}; "
                "expected 0 <= start <= end"
            )
        if end > buffer_len:
            raise SafetensorsError(
                f"{self.path.name}: tensor {name!r} ends at byte {end}, beyond the "
                f"{buffer_len}-byte data buffer"
            )

        nbytes = n_elements * _STORAGE_DTYPES[dtype].itemsize
        if end - start != nbytes:
            raise SafetensorsError(
                f"{self.path.name}: tensor {name!r} data_offsets span {end - start} bytes, "
                f"but shape {tuple(shape)} with dtype {dtype} needs {nbytes} bytes"
            )
        return TensorInfo(
            name=name,
            dtype=dtype,
            shape=tuple(shape),
            start=start,
            end=end,
            nbytes=nbytes,
            n_elements=n_elements,
        )

    def _check_disjoint(self, infos: dict[str, TensorInfo]) -> None:
        previous: TensorInfo | None = None
        for info in sorted(infos.values(), key=lambda item: (item.start, item.end)):
            if previous is not None and info.start < previous.end:
                raise SafetensorsError(
                    f"{self.path.name}: tensors {previous.name!r} [{previous.start}, "
                    f"{previous.end}) and {info.name!r} [{info.start}, {info.end}) have "
                    "overlapping byte ranges; safetensors requires disjoint tensors"
                )
            previous = info

    # -- public API -----------------------------------------------------------
    def keys(self) -> list[str]:
        """Tensor names in header order (``__metadata__`` excluded)."""
        return list(self._infos)

    def info(self, name: str) -> TensorInfo:
        """Parsed header entry for ``name``; ``KeyError`` if it is not present."""
        try:
            return self._infos[name]
        except KeyError:
            raise KeyError(
                f"tensor {name!r} is not in {self.path.name}; available: "
                f"{_preview(self._infos) or 'none'}"
            ) from None

    def metadata(self) -> dict[str, str]:
        """The header's ``__metadata__`` object (empty when absent)."""
        return dict(self._meta)

    def nbytes(self) -> int:
        """Total bytes of tensor data, i.e. the file size minus prefix and header."""
        return self._data_bytes

    def get(
        self,
        name: str,
        dtype: str | np.dtype[Any] | None = None,
        copy: bool = False,
    ) -> np.ndarray:
        """Read one tensor.

        With ``copy=False`` and no dtype conversion this is a zero-copy view into
        the mapping: read-only, and the mapping stays alive for as long as any view
        references it. ``copy=True`` always returns a writable, C-contiguous array
        that survives ``close()``. BF16 tensors are decoded to float32; pass
        ``dtype=np.uint16`` to get the undecoded stored bits instead.
        """
        info = self.info(name)
        if self._mmap is None:
            raise SafetensorsError(f"cannot read tensor {name!r}: {self.path.name} is closed")
        requested = None if dtype is None else np.dtype(dtype)
        storage = _STORAGE_DTYPES[info.dtype]
        if info.dtype == "BF16" and requested is not None and requested == np.dtype(np.uint16):
            bits = self._view(info, storage)
            return bits.copy() if copy else bits

        view = self._view(info, storage)
        array = _bf16_to_float32(view) if info.dtype == "BF16" else view
        if requested is not None and array.dtype != requested:
            array = array.astype(requested, copy=True)
        if copy:
            return np.array(array, dtype=array.dtype, order="C", copy=True)
        return array

    def _view(self, info: TensorInfo, storage: np.dtype[Any]) -> np.ndarray:
        offset = self._data_offset + info.start
        view = np.frombuffer(
            self._buffer, dtype=storage, count=info.n_elements, offset=offset
        ).reshape(info.shape)
        # The file was opened read-only; make the guarantee explicit so a stray
        # in-place update raises instead of silently failing (or corrupting a
        # shared cache in a future writable-mapping variant).
        view.flags.writeable = False
        return view

    def close(self) -> None:
        """Release the mapping and file handle (idempotent).

        If live zero-copy views still reference the mapping, ``mmap.close()``
        raises ``BufferError``; we let Python free the mapping when the last view
        dies instead of forcing callers to track view lifetimes.
        """
        buffer = self._mmap
        self._mmap = None
        if buffer is not None:
            with contextlib.suppress(BufferError):
                buffer.close()
        if not self._file.closed:
            self._file.close()

    def __enter__(self) -> SafeTensorsFile:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()

    def __len__(self) -> int:
        return len(self._infos)

    def __contains__(self, name: object) -> bool:
        return name in self._infos

    def __iter__(self) -> Iterator[str]:
        return iter(self._infos)

    def __repr__(self) -> str:
        state = "closed" if self._mmap is None else f"{len(self._infos)} tensors"
        return f"SafeTensorsFile({str(self.path)!r}, {state}, {self._data_bytes} data bytes)"


def read_safetensors(path: str | Path) -> dict[str, np.ndarray]:
    """Eagerly read every tensor in a file into writable arrays.

    The copies are deliberate: the mapping is closed on return, so views would be
    dangling, and callers of this helper (the weight mapper) want arrays they can
    convert and fuse with ``np.concatenate``.
    """
    with SafeTensorsFile(path) as reader:
        return {name: reader.get(name, copy=True) for name in reader}


def load_safetensors_dir(model_dir: str | Path) -> dict[str, np.ndarray]:
    """Load a Hugging Face checkpoint directory into ``{tensor_name: array}``.

    Handles both layouts HF produces: a single ``model.safetensors``, or sharded
    ``model-00001-of-0000N.safetensors`` files described by
    ``model.safetensors.index.json`` (whose ``weight_map`` maps a tensor name to
    the shard that owns it). Every shard is checked for disjointness so a broken
    index cannot silently shadow a tensor.

    Raises:
        SafetensorsError: the directory has no weights, a shard is missing, the
            index is malformed, or two shards declare the same tensor.
    """
    root = Path(model_dir)
    if not root.is_dir():
        raise SafetensorsError(f"model directory {root} does not exist or is not a directory")

    single = root / _SINGLE_FILE_NAME
    index_path = root / _INDEX_FILE_NAME
    if single.is_file():
        return read_safetensors(single)
    if not index_path.is_file():
        found = sorted(path.name for path in root.glob("*.safetensors"))
        detail = f" Found shard files: {', '.join(found)}." if found else ""
        raise SafetensorsError(
            f"no weights found in {root}: expected {_SINGLE_FILE_NAME} or {_INDEX_FILE_NAME}."
            f"{detail}"
        )

    try:
        payload = json.loads(index_path.read_text(encoding="utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise SafetensorsError(f"{index_path} is not valid JSON: {exc}") from exc
    if not isinstance(payload, dict):
        raise SafetensorsError(f"{index_path} must contain a JSON object")
    weight_map = payload.get("weight_map")
    if not isinstance(weight_map, dict) or not weight_map:
        raise SafetensorsError(
            f"{index_path} does not contain a non-empty 'weight_map' object; the index is "
            "malformed or the checkpoint was saved by an unsupported tool"
        )

    # Invert the index: shard file -> tensor names it must contain.
    shard_names: dict[str, list[str]] = {}
    for name, shard in weight_map.items():
        if not isinstance(name, str) or not isinstance(shard, str):
            raise SafetensorsError(
                f"{index_path}: 'weight_map' must map tensor names to shard filenames, found "
                f"{name!r}: {shard!r}"
            )
        shard_names.setdefault(shard, []).append(name)

    tensors: dict[str, np.ndarray] = {}
    owners: dict[str, str] = {}
    for shard in sorted(shard_names):
        shard_path = root / shard
        if not shard_path.is_file():
            raise SafetensorsError(
                f"{index_path.name} references shard {shard!r}, but {shard_path} does not exist"
            )
        with SafeTensorsFile(shard_path) as reader:
            present = set(reader.keys())
            for name in shard_names[shard]:
                if name not in present:
                    raise SafetensorsError(
                        f"shard {shard!r} is missing tensor {name!r} declared in {index_path.name}"
                    )
            for name in reader:
                if name in owners:
                    raise SafetensorsError(
                        f"tensor {name!r} appears in both {owners[name]!r} and {shard!r}; "
                        "shards must be disjoint"
                    )
                owners[name] = shard
                tensors[name] = reader.get(name, copy=True)
    return tensors
