"""Fail-open, read-only protobuf reader for Antigravity conversations/<id>.db."""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import sqlite3
import struct
from typing import Any

from .models import _SAFE_CONV_RE


@dataclass(frozen=True)
class DbGenRecord:
    """Decoded generation metadata row from Antigravity's conversations/<id>.db."""

    row_idx: int
    last_step_index: int | None
    model_enum_id: int | None
    model_enum: str
    backend_model: str
    display_model: str
    input_tokens: int
    cache_read_tokens: int
    output_tokens: int
    thinking_tokens: int | None
    visible_tokens: int | None
    ttfc_s: float | None
    stream_s: float | None
    attempt_count: int


def resolve_conv_db_path(app_data_dir: Path, conv_id: str) -> Path | None:
    """Return `<app_data_dir>/conversations/<conv_id>.db` if valid and present."""
    if not conv_id or not _SAFE_CONV_RE.fullmatch(conv_id):
        return None
    db_path = app_data_dir / "conversations" / f"{conv_id}.db"
    try:
        return db_path if db_path.is_file() else None
    except OSError:
        return None


def conv_db_stat_sig(db_path: Path | None) -> tuple[int, int, int, int, int]:
    """Return `(db_ino, db_size, db_mtime_ns, wal_size, wal_mtime_ns)` or zeroes."""
    if db_path is None:
        return (0, 0, 0, 0, 0)
    try:
        st = db_path.stat()
    except OSError:
        return (0, 0, 0, 0, 0)
    wal_size = 0
    wal_mtime_ns = 0
    wal_path = Path(f"{db_path}-wal")
    try:
        wst = wal_path.stat()
        wal_size = int(wst.st_size)
        wal_mtime_ns = int(wst.st_mtime_ns)
    except OSError:
        pass
    return (
        int(st.st_ino),
        int(st.st_size),
        int(st.st_mtime_ns),
        wal_size,
        wal_mtime_ns,
    )


def _read_varint(buf: bytes, idx: int) -> tuple[int, int]:
    shift = 0
    val = 0
    n = len(buf)
    while idx < n:
        b = buf[idx]
        idx += 1
        val |= (b & 0x7F) << shift
        if not (b & 0x80):
            return val, idx
        shift += 7
        if shift > 63:
            raise ValueError("varint overflow")
    raise ValueError("truncated varint")


def _iter_fields(buf: bytes) -> list[tuple[int, int, Any]]:
    """Decode raw protobuf wire fields `(field_number, wire_type, value)`."""
    idx = 0
    n = len(buf)
    out: list[tuple[int, int, Any]] = []
    while idx < n:
        tag, idx = _read_varint(buf, idx)
        field_num = tag >> 3
        wire_type = tag & 7
        if field_num <= 0:
            raise ValueError("invalid field number")
        if wire_type == 0:
            val, idx = _read_varint(buf, idx)
            out.append((field_num, 0, val))
        elif wire_type == 1:
            if idx + 8 > n:
                raise ValueError("truncated fixed64")
            val = struct.unpack("<Q", buf[idx : idx + 8])[0]
            idx += 8
            out.append((field_num, 1, val))
        elif wire_type == 2:
            ln, idx = _read_varint(buf, idx)
            if ln < 0 or idx + ln > n:
                raise ValueError("truncated length-delimited field")
            sub = buf[idx : idx + ln]
            idx += ln
            out.append((field_num, 2, sub))
        elif wire_type == 5:
            if idx + 4 > n:
                raise ValueError("truncated fixed32")
            val = struct.unpack("<I", buf[idx : idx + 4])[0]
            idx += 4
            out.append((field_num, 5, val))
        else:
            raise ValueError(f"unsupported wire type {wire_type}")
    return out


def _decode_utf8(buf: bytes) -> str:
    try:
        text = buf.decode("utf-8").strip()
    except UnicodeDecodeError:
        return ""
    if not text:
        return ""
    if not all(ch.isprintable() or ch in "\n\r\t" for ch in text):
        return ""
    return text


def _decode_duration_s(buf: bytes) -> float | None:
    """Decode a protobuf Duration `{1: seconds, 2: nanos}` into seconds."""
    try:
        fields = _iter_fields(buf)
    except ValueError:
        return None
    seconds = 0
    nanos = 0
    for fnum, wtype, val in fields:
        if wtype != 0:
            return None
        if fnum == 1:
            seconds = int(val)
        elif fnum == 2:
            nanos = int(val)
    # Protobuf int64/int32 negative values appear as 64-bit unsigned two's complement
    if seconds >= (1 << 63):
        seconds -= 1 << 64
    if nanos >= (1 << 63):
        nanos -= 1 << 64
    if seconds < 0 or nanos < 0 or nanos >= 1_000_000_000:
        return None
    total = float(seconds) + float(nanos) / 1e9
    if not math.isfinite(total) or total < 0.0:
        return None
    return total


def _parse_gen_metadata_blob(row_idx: int, blob: bytes) -> DbGenRecord | None:
    """Parse one `gen_metadata.data` protobuf blob, returning None on schema mismatch."""
    if not isinstance(blob, (bytes, bytearray, memoryview)):
        return None
    raw_bytes = bytes(blob)
    if not raw_bytes:
        return None
    try:
        top_fields = _iter_fields(raw_bytes)
    except ValueError:
        return None

    body_bytes: bytes | None = None
    for fnum, wtype, val in top_fields:
        if fnum == 1 and wtype == 2:
            body_bytes = val
            break
    if body_bytes is None:
        return None

    try:
        sub_fields = _iter_fields(body_bytes)
    except ValueError:
        return None

    model_enum_id: int | None = None
    usage_bytes: bytes | None = None
    ttfc_s: float | None = None
    stream_s: float | None = None
    attempt_count = 0
    backend_model = ""
    display_model = ""
    model_enum = ""
    last_step_index: int | None = None

    for fnum, wtype, val in sub_fields:
        if fnum == 3 and wtype == 0:
            model_enum_id = int(val)
        elif fnum == 4 and wtype == 2:
            usage_bytes = val
        elif fnum == 11 and wtype == 2:
            ttfc_s = _decode_duration_s(val)
        elif fnum == 12 and wtype == 2:
            stream_s = _decode_duration_s(val)
        elif fnum == 17 and wtype == 2:
            attempt_count += 1
        elif fnum == 19 and wtype == 2:
            backend_model = _decode_utf8(val)
        elif fnum == 20 and wtype == 2:
            try:
                kv_fields = _iter_fields(val)
            except ValueError:
                continue
            k_str = ""
            v_str = ""
            for kf, kw, kv in kv_fields:
                if kw != 2:
                    continue
                if kf == 1:
                    k_str = _decode_utf8(kv)
                elif kf == 2:
                    v_str = _decode_utf8(kv)
            if k_str == "model_enum" and v_str:
                model_enum = v_str
            elif k_str == "last_step_index" and v_str.isdigit():
                last_step_index = int(v_str)
        elif fnum == 21 and wtype == 2:
            display_model = _decode_utf8(val)

    if usage_bytes is None:
        return None

    try:
        usage_fields = _iter_fields(usage_bytes)
    except ValueError:
        return None

    usage_model_enum_id: int | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    cache_read_tokens = 0
    thinking_tokens: int | None = None
    visible_tokens: int | None = None

    for ufnum, uwtype, uval in usage_fields:
        if uwtype != 0:
            continue
        if ufnum == 1:
            usage_model_enum_id = int(uval)
        elif ufnum == 2:
            input_tokens = int(uval)
        elif ufnum == 3:
            output_tokens = int(uval)
        elif ufnum == 5:
            cache_read_tokens = int(uval)
        elif ufnum == 9:
            thinking_tokens = int(uval)
        elif ufnum == 10:
            visible_tokens = int(uval)

    if input_tokens is None or output_tokens is None:
        return None
    if (
        model_enum_id is not None
        and usage_model_enum_id is not None
        and usage_model_enum_id != model_enum_id
    ):
        return None

    return DbGenRecord(
        row_idx=int(row_idx),
        last_step_index=last_step_index,
        model_enum_id=model_enum_id,
        model_enum=model_enum,
        backend_model=backend_model,
        display_model=display_model,
        input_tokens=input_tokens,
        cache_read_tokens=cache_read_tokens,
        output_tokens=output_tokens,
        thinking_tokens=thinking_tokens,
        visible_tokens=visible_tokens,
        ttfc_s=ttfc_s,
        stream_s=stream_s,
        attempt_count=attempt_count,
    )


def read_conv_gen_metadata(db_path: Path | None) -> list[DbGenRecord]:
    """Read and decode `gen_metadata` from `conversations/<id>.db`, failing open to `[]`."""
    if db_path is None:
        return []
    try:
        if not db_path.is_file():
            return []
        uri = f"{db_path.resolve().as_uri()}?mode=ro"
    except OSError:
        return []

    conn: sqlite3.Connection | None = None
    try:
        conn = sqlite3.connect(uri, uri=True, timeout=0.5)
        has_table = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='gen_metadata'"
        ).fetchone()
        if not has_table:
            return []
        rows = conn.execute("SELECT idx, data FROM gen_metadata ORDER BY idx").fetchall()
    except (sqlite3.Error, OSError):
        return []
    finally:
        if conn is not None:
            try:
                conn.close()
            except sqlite3.Error:
                pass

    records: list[DbGenRecord] = []
    for row in rows:
        try:
            ridx = int(row[0])
            rec = _parse_gen_metadata_blob(ridx, row[1])
        except Exception:
            continue
        if rec is not None:
            records.append(rec)
    return records
