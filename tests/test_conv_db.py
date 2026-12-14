"""Tests for fail-open conversations/<id>.db protobuf enrichment."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import sqlite3
import sys
import tempfile
import unittest

TESTS_DIR = Path(__file__).resolve().parent
if str(TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(TESTS_DIR))

from helpers import write_jsonl  # noqa: E402
from agy_metrics.engine import ALL_CONVERSATIONS_ID, MetricsEngine  # noqa: E402


def _pb_varint(val: int) -> bytes:
    if val < 0:
        val &= (1 << 64) - 1
    out = bytearray()
    while True:
        b = val & 0x7F
        val >>= 7
        if val:
            out.append(b | 0x80)
        else:
            out.append(b)
            break
    return bytes(out)


def _pb_field_varint(fnum: int, val: int) -> bytes:
    return _pb_varint((fnum << 3) | 0) + _pb_varint(val)


def _pb_field_bytes(fnum: int, payload: bytes) -> bytes:
    return _pb_varint((fnum << 3) | 2) + _pb_varint(len(payload)) + payload


def _pb_field_str(fnum: int, text: str) -> bytes:
    return _pb_field_bytes(fnum, text.encode("utf-8"))


def _pb_duration(seconds_float: float) -> bytes:
    sec = int(seconds_float)
    nanos = int(round((seconds_float - sec) * 1e9))
    if nanos >= 1_000_000_000:
        sec += 1
        nanos -= 1_000_000_000
    return _pb_field_varint(1, sec) + _pb_field_varint(2, nanos)


def _pb_kv(key: str, val: str) -> bytes:
    return _pb_field_str(1, key) + _pb_field_str(2, val)


def _encode_gen_metadata_row(
    *,
    model_enum_id: int = 1532,
    usage_enum_id: int | None = None,
    input_tokens: int = 1000,
    cache_read_tokens: int = 0,
    output_tokens: int = 200,
    thinking_tokens: int | None = None,
    visible_tokens: int | None = None,
    ttfc_s: float | None = 1.5,
    stream_s: float | None = 2.0,
    attempts: int = 1,
    backend_model: str = "gemini-4-neon",
    display_model: str = "Gemini 4 Neon (High)",
    model_enum: str = "MODEL_PLACEHOLDER_M532",
    last_step_index: int | None = None,
) -> bytes:
    u_enum = model_enum_id if usage_enum_id is None else usage_enum_id
    usage = (
        _pb_field_varint(1, u_enum)
        + _pb_field_varint(2, input_tokens)
        + _pb_field_varint(3, output_tokens)
    )
    if cache_read_tokens:
        usage += _pb_field_varint(5, cache_read_tokens)
    if thinking_tokens is not None:
        usage += _pb_field_varint(9, thinking_tokens)
    if visible_tokens is not None:
        usage += _pb_field_varint(10, visible_tokens)

    body = _pb_field_varint(3, model_enum_id) + _pb_field_bytes(4, usage)
    if ttfc_s is not None:
        body += _pb_field_bytes(11, _pb_duration(ttfc_s))
    if stream_s is not None:
        body += _pb_field_bytes(12, _pb_duration(stream_s))
    for i in range(attempts):
        body += _pb_field_bytes(17, _pb_field_str(4, f"trace-{i}"))
    if backend_model:
        body += _pb_field_str(19, backend_model)
    if model_enum:
        body += _pb_field_bytes(20, _pb_kv("model_enum", model_enum))
    if last_step_index is not None:
        body += _pb_field_bytes(20, _pb_kv("last_step_index", str(last_step_index)))
    if display_model:
        body += _pb_field_str(21, display_model)

    return _pb_field_bytes(1, body)


def _write_conv_db(db_path: Path, blobs: list[tuple[int, bytes]]) -> None:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    try:
        conn.execute(
            "CREATE TABLE IF NOT EXISTS gen_metadata (idx INTEGER PRIMARY KEY, data BLOB, size INTEGER NOT NULL DEFAULT 0)"
        )
        conn.executemany(
            "INSERT OR REPLACE INTO gen_metadata (idx, data, size) VALUES (?, ?, ?)",
            [(idx, blob, len(blob)) for idx, blob in blobs],
        )
        conn.commit()
    finally:
        conn.close()


class TestConvDbEnrichment(unittest.TestCase):
    def test_exact_thinking_db_timing_roofline_and_cold_restart(self) -> None:
        """Exact thinking tokens, db_ms timing, and ttfc_s populate steps, roofline, and survive cold restart."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            brain = root / "brain"
            state = root / "state"
            cid = "db000001-1111-1111-1111-111111111111"

            t0 = datetime(2026, 12, 10, 10, 0, 0, tzinfo=timezone.utc).timestamp()

            def _iso(ep: float) -> str:
                return datetime.fromtimestamp(ep, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

            steps_data = [
                # (step_index, in_tok, cache_tok, out_tok, think_tok, vis_tok, ttfc_s, stream_s, think_txt, content_txt)
                (1, 2000, 0, 300, 120, 180, 1.25, 1.50, "", "Short answer."),
                (3, 2500, 1000, 600, 350, 250, 1.35, 3.00, "Summary", "Longer answer."),
                (5, 3000, 2000, 1000, 600, 400, 1.45, 5.00, "Summary", "Detailed answer."),
                (7, 3500, 3000, 1500, 900, 600, 1.55, 7.50, "Summary", "Full answer."),
            ]
            tr_rows: list[dict] = [
                {
                    "step_index": 0,
                    "type": "USER_INPUT",
                    "created_at": _iso(t0),
                    "content": "<USER_REQUEST>\nDB timing test\n</USER_REQUEST>",
                }
            ]
            blobs: list[tuple[int, bytes]] = []
            for row_i, (si, in_t, ca_t, out_t, th_t, vis_t, ttfc, stream, th_txt, c_txt) in enumerate(
                steps_data
            ):
                if si > 1:
                    tr_rows.append(
                        {
                            "step_index": si - 1,
                            "type": "USER_INPUT",
                            "created_at": _iso(t0 + si * 20),
                            "content": f"<USER_REQUEST>\nTurn {row_i}\n</USER_REQUEST>",
                        }
                    )
                tr_rows.append(
                    {
                        "step_index": si,
                        "type": "PLANNER_RESPONSE",
                        "created_at": _iso(t0 + si * 20 + 1),
                        "model": "gemini-4-neon-high",
                        "input_tokens": in_t,
                        "cache_read_tokens": ca_t,
                        "output_tokens": out_t,
                        "thinking": th_txt,
                        "content": c_txt,
                        "tool_calls": [],
                    }
                )
                blobs.append(
                    (
                        row_i,
                        _encode_gen_metadata_row(
                            input_tokens=in_t,
                            cache_read_tokens=ca_t,
                            output_tokens=out_t,
                            thinking_tokens=th_t,
                            visible_tokens=vis_t,
                            ttfc_s=ttfc,
                            stream_s=stream,
                            backend_model="gemini-4-neon",
                            display_model="Gemini 4 Neon (High)",
                            last_step_index=si - 1,
                        ),
                    )
                )

            write_jsonl(brain / cid / ".system_generated" / "logs" / "transcript_full.jsonl", tr_rows)
            _write_conv_db(root / "conversations" / f"{cid}.db", blobs)

            eng1 = MetricsEngine(brain_dir=brain, state_dir=state, app_data_dir=root)
            try:
                m = eng1.get_metrics(cid)
                self.assertEqual(len(m["steps"]), 4)

                # Step 0 had empty thinking summary ("") yet exact thinking tokens (120) from DB!
                s0 = m["steps"][0]
                self.assertTrue(s0["thinking_exact"])
                self.assertEqual(s0["est_thinking_tokens"], 120)
                self.assertEqual(s0["est_visible_tokens"], 180)
                self.assertEqual(s0["duration_source"], "db_ms")
                self.assertAlmostEqual(s0["duration_s"], 2.75, places=2)
                self.assertAlmostEqual(s0["ttfc_s"], 1.25, places=2)
                self.assertEqual(s0["raw_model"], "gemini-4-neon-high")

                self.assertEqual(m["totals"]["exact_thinking_steps_count"], 4)
                self.assertEqual(m["totals"]["ttfc_steps_count"], 4)
                self.assertAlmostEqual(m["totals"]["avg_ttfc_s"], 1.40, places=2)

                # Roofline should fit cleanly from the 4 db_ms steps without any hook logs
                bm = m["by_model"][0]
                self.assertTrue(bm["latency_fit"]["available"])
                self.assertEqual(bm["latency_fit"]["warm_count"], 4)
                self.assertEqual(bm["exact_thinking_steps_count"], 4)
                self.assertAlmostEqual(bm["avg_ttfc_s"], 1.40, places=2)
            finally:
                eng1.close()

            # Cold restart reads everything from SQLite rollup without re-opening transcript
            eng2 = MetricsEngine(brain_dir=brain, state_dir=state, app_data_dir=root)
            try:
                m_all = eng2.get_metrics(ALL_CONVERSATIONS_ID, window="all")
                self.assertEqual(eng2._transcript_open_count, 0)
                self.assertEqual(m_all["totals"]["exact_thinking_steps_count"], 4)
                self.assertAlmostEqual(m_all["totals"]["avg_ttfc_s"], 1.40, places=2)
                m_all_last = m_all["latest_step"]
                assert m_all_last is not None
                self.assertTrue(m_all_last["thinking_exact"])
                self.assertEqual(m_all_last["est_thinking_tokens"], 900)
                self.assertAlmostEqual(m_all_last["ttfc_s"], 1.55, places=2)
                self.assertEqual(m_all_last["duration_source"], "db_ms")
                self.assertEqual(m_all_last["raw_model"], "gemini-4-neon-high")

                m2 = eng2.get_metrics(cid)
                self.assertEqual(m2["steps"][0]["est_thinking_tokens"], 120)
                self.assertTrue(m2["steps"][0]["thinking_exact"])
                self.assertAlmostEqual(m2["steps"][0]["ttfc_s"], 1.25, places=2)
                self.assertEqual(m2["steps"][0]["duration_source"], "db_ms")
                self.assertAlmostEqual(m2["totals"]["avg_ttfc_s"], 1.40, places=2)
            finally:
                eng2.close()

    def test_backfill_worker_disambiguation_and_retry_attempts(self) -> None:
        """Historical missing model backfills, gemini-flash-worker-agy disambiguates via f21, and multi-attempt retries drop ttfc_s."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            brain = root / "brain"
            state = root / "state"
            cid = "db000002-2222-2222-2222-222222222222"

            t0 = datetime(2026, 11, 15, 8, 0, 0, tzinfo=timezone.utc).timestamp()

            def _iso(ep: float) -> str:
                return datetime.fromtimestamp(ep, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

            write_jsonl(
                brain / cid / ".system_generated" / "logs" / "transcript_full.jsonl",
                [
                    {
                        "step_index": 0,
                        "type": "USER_INPUT",
                        "created_at": _iso(t0),
                        "content": "<USER_REQUEST>\nHistorical + worker + retry\n</USER_REQUEST>",
                    },
                    # Step 1: no "model" field in transcript -> DB backfills Gemini 4 Argon (High)
                    {
                        "step_index": 1,
                        "type": "PLANNER_RESPONSE",
                        "created_at": _iso(t0 + 1),
                        "input_tokens": 1000,
                        "cache_read_tokens": 0,
                        "output_tokens": 200,
                        "content": "Argon reply.",
                        "tool_calls": [],
                    },
                    # Step 2: opaque gemini-flash-worker-agy -> DB f21 disambiguates as Gemini 4 Hydrogen (Orchestrator)
                    {
                        "step_index": 2,
                        "type": "PLANNER_RESPONSE",
                        "created_at": _iso(t0 + 10),
                        "model": "gemini-flash-worker-agy",
                        "input_tokens": 1200,
                        "cache_read_tokens": 500,
                        "output_tokens": 300,
                        "content": "Hydrogen worker reply.",
                        "tool_calls": [],
                    },
                    # Step 3: opaque gemini-flash-worker-agy -> DB f21 disambiguates as Gemini Flash, with 2 attempts + hook delayed start
                    {
                        "step_index": 3,
                        "type": "PLANNER_RESPONSE",
                        "created_at": _iso(t0 + 30),
                        "model": "gemini-flash-worker-agy",
                        "input_tokens": 1500,
                        "cache_read_tokens": 700,
                        "output_tokens": 250,
                        "content": "Legacy flash worker reply.",
                        "tool_calls": [],
                    },
                ],
            )
            # Hooks with a 10s delayed start on step 3 so hook_ms splits retry_wait_s=10.0 and duration_s=2.0
            write_jsonl(
                state / "conversations" / f"{cid}.hooks.jsonl",
                [
                    {"ts_ms": int((t0 + 1) * 1000), "event": "PreInvocation", "conversation_id": cid},
                    {"ts_ms": int((t0 + 4) * 1000), "event": "PostInvocation", "conversation_id": cid},
                    {"ts_ms": int((t0 + 10) * 1000), "event": "PreInvocation", "conversation_id": cid},
                    {"ts_ms": int((t0 + 13) * 1000), "event": "PostInvocation", "conversation_id": cid},
                    {"ts_ms": int((t0 + 20) * 1000), "event": "PreInvocation", "conversation_id": cid},
                    {"ts_ms": int((t0 + 32) * 1000), "event": "PostInvocation", "conversation_id": cid},
                ],
            )
            _write_conv_db(
                root / "conversations" / f"{cid}.db",
                [
                    (
                        0,
                        _encode_gen_metadata_row(
                            model_enum_id=1417,
                            input_tokens=1000,
                            cache_read_tokens=0,
                            output_tokens=200,
                            thinking_tokens=50,
                            visible_tokens=150,
                            ttfc_s=2.1,
                            stream_s=0.9,
                            backend_model="gemini-4-argon",
                            display_model="Gemini 4 Argon (High)",
                            last_step_index=0,
                        ),
                    ),
                    (
                        1,
                        _encode_gen_metadata_row(
                            model_enum_id=1669,
                            input_tokens=1200,
                            cache_read_tokens=500,
                            output_tokens=300,
                            thinking_tokens=100,
                            visible_tokens=200,
                            ttfc_s=1.1,
                            stream_s=1.4,
                            backend_model="gemini-flash-worker-agy",
                            display_model="Gemini 4 Hydrogen (Orchestrator)",
                            last_step_index=1,
                        ),
                    ),
                    (
                        2,
                        _encode_gen_metadata_row(
                            model_enum_id=1669,
                            input_tokens=1500,
                            cache_read_tokens=700,
                            output_tokens=250,
                            thinking_tokens=80,
                            visible_tokens=170,
                            ttfc_s=12.0,
                            stream_s=1.5,
                            attempts=2,
                            backend_model="gemini-flash-worker-agy",
                            display_model="Gemini Flash",
                            last_step_index=2,
                        ),
                    ),
                ],
            )

            eng = MetricsEngine(
                brain_dir=brain,
                state_dir=state,
                app_data_dir=root,
                as_of_date="2026-11-15",
            )
            try:
                m = eng.get_metrics(cid)
                s1, s2, s3 = m["steps"]

                self.assertEqual(s1["model_name"], "Gemini 4 Argon (High)")
                self.assertEqual(s1["raw_model"], "gemini-4-argon")
                self.assertEqual(s1["pricing_status"], "priced")

                self.assertEqual(s2["model_name"], "Gemini 4 Hydrogen (Orchestrator)")
                self.assertEqual(s2["raw_model"], "gemini-flash-worker-agy")
                self.assertEqual(s2["pricing_status"], "priced")
                self.assertAlmostEqual(s2["cost_usd"], (1200 * 1.5 + 500 * 0.075 + 300 * 7.5) / 1e6, places=6)

                self.assertEqual(s3["model_name"], "Gemini Flash")
                self.assertEqual(s3["pricing_status"], "priced")
                self.assertAlmostEqual(s3["cost_usd"], (1500 * 0.75 + 700 * 0.075 + 250 * 3.75) / 1e6, places=6)
                # Multi-attempt row keeps hook retry split & suppresses polluted ttfc_s
                self.assertIsNone(s3["ttfc_s"])
                self.assertEqual(s3["retry_count"], 1)
                self.assertAlmostEqual(s3["retry_wait_s"], 10.0, places=2)
                self.assertEqual(s3["duration_source"], "transcript_s")
                self.assertAlmostEqual(s3["duration_s"], 2.0, places=2)
            finally:
                eng.close()

    def test_fail_open_on_corrupt_db_and_schema_invariant_mismatches(self) -> None:
        """Corrupt DBs, shifted protobuf fields, and broken token sums fall back silently to transcript + hooks."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            brain = root / "brain"
            state = root / "state"
            cid_corrupt = "db000003-3333-3333-3333-333333333333"
            cid_mismatch = "db000004-4444-4444-4444-444444444444"
            cid_oob = "db000005-5555-5555-5555-555555555555"

            t0 = datetime(2026, 12, 10, 12, 0, 0, tzinfo=timezone.utc).timestamp()

            def _iso(ep: float) -> str:
                return datetime.fromtimestamp(ep, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

            for cid in (cid_corrupt, cid_mismatch, cid_oob):
                write_jsonl(
                    brain / cid / ".system_generated" / "logs" / "transcript_full.jsonl",
                    [
                        {
                            "step_index": 0,
                            "type": "USER_INPUT",
                            "created_at": _iso(t0),
                            "content": "<USER_REQUEST>\nResilience\n</USER_REQUEST>",
                        },
                        {
                            "step_index": 1,
                            "type": "PLANNER_RESPONSE",
                            "created_at": _iso(t0 + 1),
                            "model": "gemini-4-neon-high",
                            "input_tokens": 1000,
                            "cache_read_tokens": 0,
                            "output_tokens": 200,
                            "thinking": "Thinking",
                            "content": "c" * 290,
                            "tool_calls": [],
                        },
                    ],
                )
                write_jsonl(
                    state / "conversations" / f"{cid}.hooks.jsonl",
                    [
                        {"ts_ms": int((t0 + 1) * 1000), "event": "PreInvocation", "conversation_id": cid},
                        {"ts_ms": int((t0 + 5) * 1000), "event": "PostInvocation", "conversation_id": cid},
                    ],
                )

            # 1. Corrupt non-SQLite file
            corrupt_db = root / "conversations" / f"{cid_corrupt}.db"
            corrupt_db.parent.mkdir(parents=True, exist_ok=True)
            corrupt_db.write_bytes(b"NOT A SQLITE DATABASE AT ALL")

            # 2. Valid SQLite with mismatched token invariant (usage_enum != model_enum, and f9+f10 != output_tokens)
            _write_conv_db(
                root / "conversations" / f"{cid_mismatch}.db",
                [
                    (
                        0,
                        # Mismatched enum id -> rejected during parse
                        _encode_gen_metadata_row(
                            model_enum_id=1532,
                            usage_enum_id=9999,
                            input_tokens=1000,
                            output_tokens=200,
                            thinking_tokens=99,
                            visible_tokens=101,
                            ttfc_s=9.9,
                            stream_s=9.9,
                            last_step_index=0,
                        ),
                    ),
                    (
                        1,
                        # Mismatched input_tokens -> skipped
                        _encode_gen_metadata_row(
                            model_enum_id=1532,
                            input_tokens=999,
                            output_tokens=200,
                            thinking_tokens=10,
                            visible_tokens=10,
                            ttfc_s=1.0,
                            stream_s=2.0,
                            last_step_index=0,
                        ),
                    ),
                    (
                        2,
                        # Row matches tokens & step index, but f9+f10 != output_tokens -> exact thinking rejected, timing still valid
                        _encode_gen_metadata_row(
                            model_enum_id=1532,
                            input_tokens=1000,
                            output_tokens=200,
                            thinking_tokens=10,
                            visible_tokens=10,
                            ttfc_s=1.5,
                            stream_s=2.0,
                            last_step_index=0,
                        ),
                    ),
                ],
            )
            # 3. Valid SQLite with out-of-range last_step_index -> entire row rejected
            _write_conv_db(
                root / "conversations" / f"{cid_oob}.db",
                [
                    (
                        0,
                        _encode_gen_metadata_row(
                            model_enum_id=1532,
                            input_tokens=1000,
                            output_tokens=200,
                            thinking_tokens=50,
                            visible_tokens=150,
                            ttfc_s=1.0,
                            stream_s=2.0,
                            last_step_index=99,
                        ),
                    ),
                ],
            )

            eng = MetricsEngine(brain_dir=brain, state_dir=state, app_data_dir=root)
            try:
                mc = eng.get_metrics(cid_corrupt)
                sc = mc["steps"][0]
                self.assertEqual(sc["model_name"], "Gemini 4 Neon (High)")
                self.assertEqual(sc["duration_source"], "hook_ms")
                self.assertAlmostEqual(sc["duration_s"], 4.0, places=2)
                self.assertFalse(sc["thinking_exact"])
                self.assertEqual(sc["est_thinking_tokens"], 100)
                self.assertIsNone(sc["ttfc_s"])

                mm = eng.get_metrics(cid_mismatch)
                sm = mm["steps"][0]
                self.assertEqual(sm["duration_source"], "db_ms")
                self.assertAlmostEqual(sm["duration_s"], 3.5, places=2)
                self.assertAlmostEqual(sm["ttfc_s"], 1.5, places=2)
                self.assertFalse(sm["thinking_exact"])
                self.assertEqual(sm["est_thinking_tokens"], 100)

                mo = eng.get_metrics(cid_oob)
                so = mo["steps"][0]
                self.assertEqual(so["duration_source"], "hook_ms")
                self.assertAlmostEqual(so["duration_s"], 4.0, places=2)
                self.assertFalse(so["thinking_exact"])
                self.assertEqual(so["est_thinking_tokens"], 100)
                self.assertIsNone(so["ttfc_s"])
            finally:
                eng.close()


if __name__ == "__main__":
    unittest.main()
