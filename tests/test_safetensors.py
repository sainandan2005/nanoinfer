"""Tests for the from-scratch safetensors reader.

Every file is synthesised in ``tmp_path`` from the format description itself (a
u64 header length, JSON, raw buffer), so the suite never needs a download and
never trusts the reader to write its own test fixtures.
"""

from __future__ import annotations

import json
import struct
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from nanoinfer.safetensors import (
    SafetensorsError,
    SafeTensorsFile,
    TensorInfo,
    load_safetensors_dir,
    read_safetensors,
)


# -- synthetic file builders ---------------------------------------------------
def _pack_header(header: dict[str, Any]) -> bytes:
    """Serialise a header the way real writers do: JSON padded with spaces to 8B."""
    raw = json.dumps(header).encode("utf-8")
    raw += b" " * (-len(raw) % 8)
    return struct.pack("<Q", len(raw)) + raw


def write_file(
    path: Path,
    entries: dict[str, dict[str, Any]],
    payload: bytes,
    metadata: dict[str, Any] | None = None,
) -> None:
    header: dict[str, Any] = dict(entries)
    if metadata is not None:
        header["__metadata__"] = metadata
    path.write_bytes(_pack_header(header) + payload)


def write_tensors(
    path: Path,
    tensors: dict[str, tuple[str, np.ndarray]],
    *,
    metadata: dict[str, str] | None = None,
    header_order: list[str] | None = None,
) -> None:
    """Write a valid file: the payload is laid out in header order."""
    entries: dict[str, dict[str, Any]] = {}
    payload = bytearray()
    for name in header_order or list(tensors):
        code, array = tensors[name]
        data = np.ascontiguousarray(array).tobytes()
        start = len(payload)
        payload += data
        entries[name] = {
            "dtype": code,
            "shape": list(array.shape),
            "data_offsets": [start, start + len(data)],
        }
    write_file(path, entries, bytes(payload), metadata)


def write_raw(path: Path, header: bytes, payload: bytes = b"") -> None:
    padded = header + b" " * (-len(header) % 8)
    path.write_bytes(struct.pack("<Q", len(padded)) + padded + payload)


# -- happy paths ---------------------------------------------------------------
def test_roundtrip_f32_and_f16(tmp_path: Path) -> None:
    path = tmp_path / "basic.safetensors"
    f32 = np.arange(12, dtype=np.float32).reshape(3, 4)
    f16 = np.linspace(-1.0, 1.0, 5, dtype=np.float16)
    write_tensors(
        path,
        {"a": ("F32", f32), "b": ("F16", f16)},
        metadata={"format": "pt", "note": "unit-test"},
    )

    with SafeTensorsFile(path) as reader:
        assert reader.keys() == ["a", "b"]
        assert len(reader) == 2
        assert "a" in reader and "__metadata__" not in reader
        assert reader.metadata() == {"format": "pt", "note": "unit-test"}
        assert reader.nbytes() == f32.nbytes + f16.nbytes

        info = reader.info("a")
        assert isinstance(info, TensorInfo)
        assert info.name == "a"
        assert info.dtype == "F32"
        assert info.shape == (3, 4)
        assert info.n_elements == 12
        assert info.nbytes == 48
        assert (info.start, info.end) == (0, 48)

        np.testing.assert_array_equal(reader.get("a", copy=True), f32)
        np.testing.assert_array_equal(reader.get("b", copy=True), f16)
        assert reader.get("b", copy=True).dtype == np.float16


def test_dtype_argument_casts_values(tmp_path: Path) -> None:
    path = tmp_path / "cast.safetensors"
    values = np.array([0.5, -1.25, 3.0], dtype=np.float32)
    write_tensors(path, {"x": ("F32", values)})

    with SafeTensorsFile(path) as reader:
        assert reader.get("x", dtype=np.float64).dtype == np.float64
        np.testing.assert_array_equal(reader.get("x", dtype=np.float64), values.astype(np.float64))
        half = reader.get("x", dtype="float16")
        assert half.dtype == np.float16
        np.testing.assert_array_equal(half, values.astype(np.float16))


def test_every_supported_storage_dtype_roundtrips(tmp_path: Path) -> None:
    path = tmp_path / "dtypes.safetensors"
    arrays = {
        "F64": np.array([1.5, -2.25], dtype=np.float64),
        "F32": np.array([1.5, -2.25], dtype=np.float32),
        "F16": np.array([1.5, -2.25], dtype=np.float16),
        "I64": np.array([-(2**40), 7], dtype=np.int64),
        "I32": np.array([-(2**20), 7], dtype=np.int32),
        "I16": np.array([-300, 7], dtype=np.int16),
        "I8": np.array([-3, 7], dtype=np.int8),
        "U8": np.array([3, 250], dtype=np.uint8),
        "BOOL": np.array([True, False], dtype=np.bool_),
    }
    write_tensors(path, {code: (code, array) for code, array in arrays.items()})

    with SafeTensorsFile(path) as reader:
        for code, array in arrays.items():
            got = reader.get(code, copy=True)
            assert got.dtype == array.dtype, code
            np.testing.assert_array_equal(got, array)
            assert reader.info(code).nbytes == array.nbytes


def test_bf16_roundtrip_is_bit_exact(tmp_path: Path) -> None:
    path = tmp_path / "bf16.safetensors"
    # 0.0, -0.0, 1.0, -2.0, +inf, smallest subnormal, 2**-127-ish
    bits = np.array([0x0000, 0x8000, 0x3F80, 0xC000, 0x7F80, 0x0001, 0x0080], dtype=np.uint16)
    write_tensors(path, {"bf": ("BF16", bits)})

    with SafeTensorsFile(path) as reader:
        expected = (bits.astype(np.uint32) << 16).view(np.float32)
        decoded = reader.get("bf", dtype=np.float32, copy=True)
        assert decoded.dtype == np.float32
        # Compare raw bits so NaN payloads and signed zero cannot hide behind ==.
        np.testing.assert_array_equal(decoded.view(np.uint32), expected.view(np.uint32))
        # Default output dtype for BF16 is float32, not uint16.
        assert reader.get("bf", copy=True).dtype == np.float32
        # Escape hatch for callers who want the stored bits verbatim.
        raw = reader.get("bf", dtype=np.uint16, copy=True)
        assert raw.dtype == np.uint16
        np.testing.assert_array_equal(raw, bits)


def test_offsets_follow_buffer_and_header_order_is_irrelevant(tmp_path: Path) -> None:
    path = tmp_path / "order.safetensors"
    a = np.arange(6, dtype=np.float32).reshape(2, 3)  # written first in the buffer
    b = np.arange(4, dtype=np.float32) + 100.0  # second in the buffer
    entries = {
        # Header order deliberately reversed relative to the payload layout.
        "b": {"dtype": "F32", "shape": [4], "data_offsets": [a.nbytes, a.nbytes + b.nbytes]},
        "a": {"dtype": "F32", "shape": [2, 3], "data_offsets": [0, a.nbytes]},
    }
    path.write_bytes(_pack_header(entries) + a.tobytes() + b.tobytes())

    with SafeTensorsFile(path) as reader:
        assert reader.keys() == ["b", "a"]
        np.testing.assert_array_equal(reader.get("a", copy=True), a)
        np.testing.assert_array_equal(reader.get("b", copy=True), b)
        assert reader.info("b").start == a.nbytes
        assert reader.info("b").end == a.nbytes + b.nbytes


def test_get_without_copy_is_a_read_only_zero_copy_view(tmp_path: Path) -> None:
    path = tmp_path / "view.safetensors"
    values = np.arange(6, dtype=np.float32).reshape(2, 3)
    write_tensors(path, {"x": ("F32", values)})

    with SafeTensorsFile(path) as reader:
        view = reader.get("x")
        assert view.flags.owndata is False
        assert view.flags.writeable is False
        assert view.base is not None  # a memoryview over the mmap
        np.testing.assert_array_equal(view, values)
        with pytest.raises(ValueError, match="read-only"):
            view[0, 0] = 7.0

        copied = reader.get("x", copy=True)
        assert copied.flags.owndata is True
        assert copied.flags.writeable is True
        assert copied.flags.c_contiguous is True
        np.testing.assert_array_equal(copied, values)

    eager = read_safetensors(path)
    assert eager["x"].flags.owndata is True
    assert eager["x"].flags.writeable is True
    np.testing.assert_array_equal(eager["x"], values)


def test_close_with_live_view_defers_unmapping(tmp_path: Path) -> None:
    path = tmp_path / "lifetime.safetensors"
    values = np.arange(4, dtype=np.float32)
    write_tensors(path, {"x": ("F32", values)})

    reader = SafeTensorsFile(path)
    view = reader.get("x")
    reader.close()  # must not raise BufferError while a view is alive
    with pytest.raises(SafetensorsError, match="closed"):
        reader.get("x")
    # The mapping is still alive because the view references it.
    np.testing.assert_array_equal(view, values)


def test_metadata_method_returns_a_copy_and_repr_mentions_file(tmp_path: Path) -> None:
    path = tmp_path / "meta.safetensors"
    values = np.ones(3, dtype=np.float32)
    write_tensors(path, {"x": ("F32", values)}, metadata={"k": "v"})

    with SafeTensorsFile(path) as reader:
        meta = reader.metadata()
        meta["k"] = "mutated"
        assert reader.metadata() == {"k": "v"}
        assert str(path.name) in repr(reader)
        assert list(iter(reader)) == ["x"]


def test_unknown_tensor_raises_keyerror(tmp_path: Path) -> None:
    path = tmp_path / "known.safetensors"
    write_tensors(path, {"x": ("F32", np.zeros(2, dtype=np.float32))})
    with SafeTensorsFile(path) as reader:
        with pytest.raises(KeyError, match="nope"):
            reader.info("nope")
        with pytest.raises(KeyError, match="nope"):
            reader.get("nope")


# -- format validation ---------------------------------------------------------
def test_error_missing_file(tmp_path: Path) -> None:
    with pytest.raises(SafetensorsError, match="not found"):
        SafeTensorsFile(tmp_path / "absent.safetensors")


def test_error_file_shorter_than_prefix(tmp_path: Path) -> None:
    path = tmp_path / "short.safetensors"
    path.write_bytes(b"\x00\x00\x00\x00")
    with pytest.raises(SafetensorsError, match="at least 8 bytes"):
        SafeTensorsFile(path)


def test_error_header_length_exceeds_file(tmp_path: Path) -> None:
    path = tmp_path / "liar.safetensors"
    path.write_bytes(struct.pack("<Q", 12345) + b"{}")
    with pytest.raises(SafetensorsError, match="header length"):
        SafeTensorsFile(path)


def test_error_header_is_not_json(tmp_path: Path) -> None:
    path = tmp_path / "garbage.safetensors"
    write_raw(path, b"{not json")
    with pytest.raises(SafetensorsError, match="not valid JSON"):
        SafeTensorsFile(path)


def test_error_header_is_not_an_object(tmp_path: Path) -> None:
    path = tmp_path / "list.safetensors"
    write_raw(path, b"[]")
    with pytest.raises(SafetensorsError, match="must be an object"):
        SafeTensorsFile(path)


@pytest.mark.parametrize(
    ("entries", "payload", "match"),
    [
        (
            {"x": {"dtype": "I4", "shape": [1], "data_offsets": [0, 1]}},
            b"\x00",
            "unsupported dtype",
        ),
        ({"x": {"dtype": "F32", "shape": [1]}}, b"\x00" * 4, "missing required key"),
        ({"x": {"dtype": "F32", "shape": "bad", "data_offsets": [0, 4]}}, b"\x00" * 4, "'shape'"),
        (
            {"x": {"dtype": "F32", "shape": [-1], "data_offsets": [0, 4]}},
            b"\x00" * 4,
            "non-negative",
        ),
        ({"x": {"dtype": "F32", "shape": [1], "data_offsets": [0]}}, b"\x00" * 4, "data_offsets"),
        (
            {"x": {"dtype": "F32", "shape": [1], "data_offsets": [-1, 4]}},
            b"\x00" * 4,
            "invalid data_offsets",
        ),
        ({"x": []}, b"", "must be a JSON object"),
        (
            {"x": {"dtype": "F32", "shape": [0], "data_offsets": [0, 0]}},
            b"",
            "zero elements",
        ),
        (
            {"x": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}},
            b"\x00" * 2,
            "data buffer",
        ),
        (
            {"x": {"dtype": "F32", "shape": [2], "data_offsets": [0, 4]}},
            b"\x00" * 4,
            "needs 8 bytes",
        ),
    ],
)
def test_header_entry_validation_errors(
    tmp_path: Path, entries: dict[str, Any], payload: bytes, match: str
) -> None:
    path = tmp_path / "bad.safetensors"
    write_file(path, entries, payload)
    with pytest.raises(SafetensorsError, match=match):
        SafeTensorsFile(path)


def test_error_overlapping_tensor_ranges(tmp_path: Path) -> None:
    path = tmp_path / "overlap.safetensors"
    entries = {
        "a": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]},
        "b": {"dtype": "F32", "shape": [2], "data_offsets": [4, 12]},
    }
    write_file(path, entries, b"\x00" * 12)
    with pytest.raises(SafetensorsError, match="overlapping"):
        SafeTensorsFile(path)


def test_error_bad_metadata(tmp_path: Path) -> None:
    path = tmp_path / "meta.safetensors"
    entries = {"x": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}}
    write_file(path, entries, b"\x00" * 4, metadata={"not": 1})
    with pytest.raises(SafetensorsError, match="__metadata__"):
        SafeTensorsFile(path)


def test_error_tensor_mentioned_in_message(tmp_path: Path) -> None:
    path = tmp_path / "named.safetensors"
    entries = {"broken_tensor": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}}
    write_file(path, entries, b"\x00" * 2)
    with pytest.raises(SafetensorsError, match="broken_tensor"):
        SafeTensorsFile(path)


# -- directory loading ---------------------------------------------------------
def test_load_single_file_directory(tmp_path: Path) -> None:
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    a = np.arange(6, dtype=np.float32).reshape(2, 3)
    write_tensors(model_dir / "model.safetensors", {"a": ("F32", a)})

    loaded = load_safetensors_dir(model_dir)
    assert set(loaded) == {"a"}
    np.testing.assert_array_equal(loaded["a"], a)
    assert loaded["a"].flags.writeable and loaded["a"].flags.owndata


def test_load_sharded_directory(tmp_path: Path) -> None:
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    a = np.arange(6, dtype=np.float32).reshape(2, 3)
    b = np.arange(3, dtype=np.float32) + 10.0
    c = np.arange(4, dtype=np.float32) + 100.0
    shard1 = "model-00001-of-00002.safetensors"
    shard2 = "model-00002-of-00002.safetensors"
    write_tensors(model_dir / shard1, {"a": ("F32", a), "b": ("F32", b)})
    write_tensors(model_dir / shard2, {"c": ("F32", c)})
    index = {
        "metadata": {"total_size": a.nbytes + b.nbytes + c.nbytes},
        "weight_map": {"a": shard1, "b": shard1, "c": shard2},
    }
    (model_dir / "model.safetensors.index.json").write_text(json.dumps(index), encoding="utf-8")

    loaded = load_safetensors_dir(model_dir)
    assert set(loaded) == {"a", "b", "c"}
    np.testing.assert_array_equal(loaded["a"], a)
    np.testing.assert_array_equal(loaded["b"], b)
    np.testing.assert_array_equal(loaded["c"], c)
    assert all(array.flags.writeable for array in loaded.values())


def test_error_directory_without_weights(tmp_path: Path) -> None:
    (tmp_path / "unrelated.bin").write_bytes(b"")
    with pytest.raises(SafetensorsError, match="no weights found"):
        load_safetensors_dir(tmp_path)


def test_error_missing_shard(tmp_path: Path) -> None:
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    shard1 = "model-00001-of-00002.safetensors"
    shard2 = "model-00002-of-00002.safetensors"
    write_tensors(model_dir / shard1, {"a": ("F32", np.zeros(2, dtype=np.float32))})
    index = {"weight_map": {"a": shard1, "b": shard2}}
    (model_dir / "model.safetensors.index.json").write_text(json.dumps(index), encoding="utf-8")
    with pytest.raises(SafetensorsError, match="does not exist"):
        load_safetensors_dir(model_dir)


def test_error_duplicate_tensor_across_shards(tmp_path: Path) -> None:
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    shard1 = "model-00001-of-00002.safetensors"
    shard2 = "model-00002-of-00002.safetensors"
    shared = np.zeros(2, dtype=np.float32)
    write_tensors(model_dir / shard1, {"a": ("F32", shared)})
    # Shard 2 owns "b" according to the index but physically also carries "a".
    write_tensors(model_dir / shard2, {"a": ("F32", shared), "b": ("F32", shared)})
    index = {"weight_map": {"a": shard1, "b": shard2}}
    (model_dir / "model.safetensors.index.json").write_text(json.dumps(index), encoding="utf-8")
    with pytest.raises(SafetensorsError, match="disjoint"):
        load_safetensors_dir(model_dir)


def test_error_index_declares_absent_tensor(tmp_path: Path) -> None:
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    shard1 = "model-00001-of-00002.safetensors"
    write_tensors(model_dir / shard1, {"a": ("F32", np.zeros(2, dtype=np.float32))})
    index = {"weight_map": {"ghost": shard1}}
    (model_dir / "model.safetensors.index.json").write_text(json.dumps(index), encoding="utf-8")
    with pytest.raises(SafetensorsError, match="missing tensor"):
        load_safetensors_dir(model_dir)


def test_error_index_is_not_json(tmp_path: Path) -> None:
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    (model_dir / "model.safetensors.index.json").write_text("{nope", encoding="utf-8")
    with pytest.raises(SafetensorsError, match="not valid JSON"):
        load_safetensors_dir(model_dir)


def test_error_index_without_weight_map(tmp_path: Path) -> None:
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    (model_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": 0}}), encoding="utf-8"
    )
    with pytest.raises(SafetensorsError, match="weight_map"):
        load_safetensors_dir(model_dir)


def test_error_path_is_not_a_directory(tmp_path: Path) -> None:
    not_a_dir = tmp_path / "weights.safetensors"
    not_a_dir.write_bytes(b"")
    with pytest.raises(SafetensorsError, match="not a directory"):
        load_safetensors_dir(not_a_dir)
