"""Tests for transcript/hook parsing, context breakdown, and subagent rollups."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import tempfile
import unittest

TESTS_DIR = Path(__file__).resolve().parent
if str(TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(TESTS_DIR))

from helpers import write_jsonl  # noqa: E402
from agy_metrics.engine import ALL_CONVERSATIONS_ID, MetricsEngine  # noqa: E402
from agy_metrics.models import humanize_model_name, normalize_step_model  # noqa: E402


class TestParserAndSubagents(unittest.TestCase):
    def test_synthetic_trajectory_hooks_and_subagent_rollup(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            brain = root / "brain"
            state = root / "state"
            parent_id = "11111111-1111-1111-1111-111111111111"
            sub_id = "22222222-2222-2222-2222-222222222222"

            parent_log = brain / parent_id / ".system_generated" / "logs" / "transcript_full.jsonl"
            write_jsonl(
                parent_log,
                [
                    {
                        "step_index": 0,
                        "type": "USER_INPUT",
                        "created_at": "2026-11-14T05:00:00Z",
                        "content": "<USER_REQUEST>\nAnalyze repo layout\n</USER_REQUEST>\n<USER_SETTINGS_CHANGE>\nThe user changed setting `Model Selection` from None to Gemini 4 Carbon (High). No need to comment.\n</USER_SETTINGS_CHANGE>",
                    },
                    {
                        "step_index": 1,
                        "type": "PLANNER_RESPONSE",
                        "created_at": "2026-11-14T05:00:01Z",
                        "input_tokens": 10000,
                        "cache_read_tokens": 0,
                        "output_tokens": 500,
                        "thinking": "Planning tool calls...",
                        "content": "",
                        "tool_calls": [
                            {"name": "read_file", "args": {"Path": '"/tmp/a.py"'}},
                            {"name": "invoke_subagent", "args": {"Role": '"Codebase Researcher"'}},
                        ],
                    },
                    {
                        "step_index": 2,
                        "type": "GENERIC",
                        "created_at": "2026-11-14T05:00:05Z",
                        "content": "Created At: 2026-11-14T05:00:05Z\nCompleted At: 2026-11-14T05:00:06Z\n" + ("x" * 380),
                    },
                    {
                        "step_index": 3,
                        "type": "GENERIC",
                        "created_at": "2026-11-14T05:00:05Z",
                        "content": f"Created At: 2026-11-14T05:00:05Z\nCompleted At: 2026-11-14T05:00:09Z\nLaunched subagent {sub_id}\n",
                    },
                    {
                        "step_index": 4,
                        "type": "PLANNER_RESPONSE",
                        "created_at": "2026-11-14T05:00:10Z",
                        "input_tokens": 1200,
                        "cache_read_tokens": 10000,
                        "output_tokens": 200,
                        "thinking": "",
                        "content": "All done analyzing.",
                        "tool_calls": [],
                    },
                ],
            )

            sub_log = brain / sub_id / ".system_generated" / "logs" / "transcript_full.jsonl"
            write_jsonl(
                sub_log,
                [
                    {
                        "step_index": 0,
                        "type": "USER_INPUT",
                        "created_at": "2026-11-14T05:00:06Z",
                        "content": "Research sub-task",
                    },
                    {
                        "step_index": 1,
                        "type": "PLANNER_RESPONSE",
                        "created_at": "2026-11-14T05:00:06Z",
                        "input_tokens": 4000,
                        "cache_read_tokens": 1000,
                        "output_tokens": 150,
                        "thinking": "",
                        "content": "Subagent summary.",
                        "tool_calls": [],
                    },
                ],
            )

            ep1 = int(datetime(2026, 11, 14, 5, 0, 1, tzinfo=timezone.utc).timestamp() * 1000)
            ep4 = int(datetime(2026, 11, 14, 5, 0, 10, tzinfo=timezone.utc).timestamp() * 1000)
            write_jsonl(
                state / "conversations" / f"{parent_id}.hooks.jsonl",
                [
                    {"ts_ms": ep1, "event": "PreInvocation", "conversation_id": parent_id},
                    {"ts_ms": ep1 + 8000, "event": "PostInvocation", "conversation_id": parent_id},
                    {"ts_ms": ep4, "event": "PreInvocation", "conversation_id": parent_id},
                    {"ts_ms": ep4 + 2500, "event": "PostInvocation", "conversation_id": parent_id},
                ],
            )

            engine = MetricsEngine(brain_dir=brain, state_dir=state)
            try:
                metrics = engine.get_metrics(parent_id)

                self.assertEqual(metrics["model_name"], "Gemini 4 Carbon (High)")
                self.assertEqual(metrics["planner_steps_count"], 2)

                s1, s2 = metrics["steps"]
                self.assertEqual(s1["total_context"], 10000)
                self.assertEqual(s1["tool_exec_s"], 4.0)
                self.assertEqual(s1["duration_s"], 4.0)
                self.assertEqual(s1["duration_source"], "hook_ms")
                self.assertEqual(s1["effective_tps"], 125.0)
                self.assertGreater(s1["est_thinking_tokens"], 0)

                self.assertEqual(s2["total_context"], 11200)
                self.assertEqual(s2["est_thinking_tokens"], 0)
                self.assertEqual(s2["est_visible_tokens"], 200)
                self.assertEqual(s2["duration_s"], 2.5)
                self.assertEqual(s2["duration_source"], "hook_ms")
                self.assertEqual(s2["effective_tps"], 80.0)

                brk = metrics["context"]["breakdown"]
                self.assertEqual(
                    brk["system_tokens"]
                    + brk["summary_tokens"]
                    + brk["tool_tokens"]
                    + brk["model_tokens"]
                    + brk["user_tokens"],
                    metrics["context"]["current_tokens"],
                )
                self.assertEqual(brk["summary_tokens"], 0)
                self.assertGreater(brk["system_tokens"], 9900)

                self.assertEqual(metrics["subagents"]["count"], 1)
                self.assertEqual(metrics["subagents"]["items"][0]["role"], "Codebase Researcher")
                self.assertEqual(metrics["subagents"]["totals"]["output_tokens"], 150)
                self.assertEqual(metrics["grand_totals"]["output_tokens"], 850)
            finally:
                engine.close()

    def test_partial_jsonl_line_handling(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            brain = root / "brain"
            state = root / "state"
            cid = "bbbbbbbb-bbbb-bbbb-bbbb-bbbbbbbbbbbb"
            log_path = brain / cid / ".system_generated" / "logs" / "transcript_full.jsonl"
            log_path.parent.mkdir(parents=True, exist_ok=True)
            partial = (
                json.dumps(
                    {
                        "step_index": 0,
                        "type": "USER_INPUT",
                        "created_at": "2026-11-14T05:00:00Z",
                        "content": "Test partial",
                    }
                )
                + "\n"
                + '{"step_index":1,"type":"PLANNER_RESPONSE","input_tokens":1000,'
            )
            log_path.write_text(partial, encoding="utf-8")

            engine = MetricsEngine(brain_dir=brain, state_dir=state)
            try:
                m1 = engine.get_metrics(cid)
                self.assertEqual(m1["planner_steps_count"], 0)

                with open(log_path, "a", encoding="utf-8") as f:
                    f.write(
                        '"cache_read_tokens":200,"output_tokens":50,"content":"ok","tool_calls":[]}\n'
                    )

                m2 = engine.get_metrics(cid)
                self.assertEqual(m2["planner_steps_count"], 1)
                self.assertEqual(m2["context"]["current_tokens"], 1200)
            finally:
                engine.close()

    def test_orchestrator_multi_model_attribution_and_aggregation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            brain = root / "brain"
            state = root / "state"
            cid = "eeeeeeee-eeee-eeee-eeee-eeeeeeeeeeee"
            sub_id = "ffffffff-ffff-ffff-ffff-ffffffffffff"

            def ms(h: int, m: int, s: int) -> int:
                return int(
                    datetime(2026, 11, 14, h, m, s, tzinfo=timezone.utc).timestamp() * 1000
                )

            write_jsonl(
                brain / cid / ".system_generated" / "logs" / "transcript_full.jsonl",
                [
                    {
                        "step_index": 0,
                        "type": "USER_INPUT",
                        "created_at": "2026-11-14T06:00:00Z",
                        "content": "<USER_REQUEST>\nInitial question\n</USER_REQUEST>\n<USER_SETTINGS_CHANGE>\nThe user changed setting `Model Selection` from None to Gemini 4 Carbon (High). No need to comment.\n</USER_SETTINGS_CHANGE>",
                    },
                    {
                        "step_index": 1,
                        "type": "PLANNER_RESPONSE",
                        "created_at": "2026-11-14T06:00:01Z",
                        "input_tokens": 10000,
                        "cache_read_tokens": 0,
                        "output_tokens": 200,
                        "thinking": "",
                        "content": "Initial reply.",
                        "tool_calls": [],
                    },
                    {
                        "step_index": 2,
                        "type": "USER_INPUT",
                        "created_at": "2026-11-14T06:01:00Z",
                        "content": "<USER_REQUEST>\nImplement v0.2\n</USER_REQUEST>\n<USER_SETTINGS_CHANGE>\nThe user changed setting `Model Selection` from Gemini 4 Carbon (High) to Orchestrator (Carbon). No need to comment.\n</USER_SETTINGS_CHANGE>",
                    },
                    {
                        "step_index": 3,
                        "type": "PLANNER_RESPONSE",
                        "created_at": "2026-11-14T06:01:01Z",
                        "input_tokens": 12000,
                        "cache_read_tokens": 0,
                        "output_tokens": 400,
                        "thinking": "Planning step 1...",
                        "content": "",
                        "tool_calls": [{"name": "exit_plan_mode", "args": {"plan": '"Step 1"'}}],
                    },
                    {
                        "step_index": 4,
                        "type": "GENERIC",
                        "created_at": "2026-11-14T06:01:05Z",
                        "content": "Created At: 2026-11-14T06:01:05Z\nCompleted At: 2026-11-14T06:01:06Z\nPlan approved.",
                    },
                    {
                        "step_index": 5,
                        "type": "SYSTEM_MESSAGE",
                        "created_at": "2026-11-14T06:01:07Z",
                        "content": "<SYSTEM_MESSAGE>\nPlan mode is off: this turn runs on the execution model.\n</SYSTEM_MESSAGE>",
                    },
                    {
                        "step_index": 6,
                        "type": "PLANNER_RESPONSE",
                        "created_at": "2026-11-14T06:01:08Z",
                        "input_tokens": 13000,
                        "cache_read_tokens": 0,
                        "output_tokens": 600,
                        "thinking": "",
                        "content": "",
                        "tool_calls": [
                            {"name": "invoke_subagent", "args": {"Role": '"Reviewer"', "Model": '"flash"'}}
                        ],
                    },
                    {
                        "step_index": 7,
                        "type": "GENERIC",
                        "created_at": "2026-11-14T06:01:10Z",
                        "content": f"Created At: 2026-11-14T06:01:10Z\nCompleted At: 2026-11-14T06:01:12Z\nSpawned {sub_id}",
                    },
                    {
                        "step_index": 8,
                        "type": "PLANNER_RESPONSE",
                        "created_at": "2026-11-14T06:01:13Z",
                        "input_tokens": 1000,
                        "cache_read_tokens": 13600,
                        "output_tokens": 300,
                        "thinking": "",
                        "content": "Done executing.",
                        "tool_calls": [],
                    },
                    {
                        "step_index": 9,
                        "type": "USER_INPUT",
                        "created_at": "2026-11-14T06:02:00Z",
                        "content": "<USER_REQUEST>\nFollow-up review\n</USER_REQUEST>",
                    },
                    {
                        "step_index": 10,
                        "type": "CHECKPOINT",
                        "created_at": "2026-11-14T06:02:01Z",
                        "input_tokens": 500,
                        "cache_read_tokens": 14100,
                        "output_tokens": 1800,
                        "content": "# Resuming\n<summary>\n" + ("a" * 3800) + "\n</summary>",
                    },
                    {
                        "step_index": 11,
                        "type": "PLANNER_RESPONSE",
                        "created_at": "2026-11-14T06:02:02Z",
                        "input_tokens": 8000,
                        "cache_read_tokens": 0,
                        "output_tokens": 250,
                        "thinking": "Reviewing after checkpoint...",
                        "content": "Reviewed cleanly.",
                        "tool_calls": [],
                    },
                ],
            )

            write_jsonl(
                brain / sub_id / ".system_generated" / "logs" / "transcript_full.jsonl",
                [
                    {
                        "step_index": 0,
                        "type": "USER_INPUT",
                        "created_at": "2026-11-14T06:01:10Z",
                        "content": "Review diff",
                    },
                    {
                        "step_index": 1,
                        "type": "PLANNER_RESPONSE",
                        "created_at": "2026-11-14T06:01:11Z",
                        "input_tokens": 2000,
                        "cache_read_tokens": 500,
                        "output_tokens": 120,
                        "thinking": "",
                        "content": "LGTM",
                        "tool_calls": [],
                    },
                ],
            )

            write_jsonl(
                state / "conversations" / f"{cid}.hooks.jsonl",
                [
                    {"ts_ms": ms(6, 0, 1), "event": "PreInvocation", "conversation_id": cid},
                    {"ts_ms": ms(6, 0, 3), "event": "PostInvocation", "conversation_id": cid},
                    {"ts_ms": ms(6, 1, 1), "event": "PreInvocation", "conversation_id": cid},
                    {"ts_ms": ms(6, 1, 6), "event": "PostInvocation", "conversation_id": cid},
                    {"ts_ms": ms(6, 1, 8), "event": "PreInvocation", "conversation_id": cid},
                    {"ts_ms": ms(6, 1, 12), "event": "PostInvocation", "conversation_id": cid},
                    {"ts_ms": ms(6, 1, 13), "event": "PreInvocation", "conversation_id": cid},
                    {"ts_ms": ms(6, 1, 14), "event": "PostInvocation", "conversation_id": cid},
                    {"ts_ms": ms(6, 2, 2), "event": "PreInvocation", "conversation_id": cid},
                    {"ts_ms": ms(6, 2, 4), "event": "PostInvocation", "conversation_id": cid},
                ],
            )

            engine = MetricsEngine(brain_dir=brain, state_dir=state)
            try:
                metrics = engine.get_metrics(cid)

                self.assertEqual(metrics["model_name"], "Orchestrator (Carbon) · Planner")
                steps = metrics["steps"]
                self.assertEqual(
                    [s["model_name"] for s in steps],
                    [
                        "Gemini 4 Carbon (High)",
                        "Orchestrator (Carbon) · Planner",
                        "Orchestrator (Carbon) · Executor",
                        "Orchestrator (Carbon) · Executor",
                        "Orchestrator (Carbon) · Planner",
                        "Orchestrator (Carbon) · Planner",
                    ],
                )
                self.assertEqual(
                    [s["step_kind"] for s in steps],
                    ["planner", "planner", "planner", "planner", "checkpoint", "planner"],
                )
                self.assertEqual(
                    [s["model_switched"] for s in steps],
                    [False, True, True, False, True, False],
                )
                ckpt_step, post_step = steps[4], steps[5]
                self.assertIsNone(ckpt_step["duration_s"])
                self.assertIsNone(ckpt_step["effective_tps"])
                self.assertGreater(ckpt_step["est_thinking_tokens"], 0)
                self.assertFalse(ckpt_step["compacted"])
                self.assertTrue(post_step["compacted"])

                brk = metrics["context"]["breakdown"]
                self.assertGreater(brk["system_tokens"], 0)
                self.assertGreater(brk["summary_tokens"], 0)
                self.assertEqual(brk["tool_tokens"], 0)
                self.assertEqual(brk["model_tokens"], 0)
                self.assertEqual(
                    brk["system_tokens"]
                    + brk["summary_tokens"]
                    + brk["tool_tokens"]
                    + brk["model_tokens"]
                    + brk["user_tokens"],
                    metrics["context"]["current_tokens"],
                )

                self.assertEqual(metrics["subagents"]["count"], 1)
                self.assertEqual(metrics["subagents"]["items"][0]["model_name"], "Subagent · Gemini Flash")

                by_model = {bm["model_name"]: bm for bm in metrics["by_model"]}
                self.assertEqual(
                    set(by_model),
                    {
                        "Gemini 4 Carbon (High)",
                        "Orchestrator (Carbon) · Planner",
                        "Orchestrator (Carbon) · Executor",
                        "Subagent · Gemini Flash",
                    },
                )
                self.assertEqual(
                    [bm["model_name"] for bm in metrics["by_model"]],
                    [
                        "Gemini 4 Carbon (High)",
                        "Orchestrator (Carbon) · Planner",
                        "Orchestrator (Carbon) · Executor",
                        "Subagent · Gemini Flash",
                    ],
                )
                self.assertEqual(by_model["Gemini 4 Carbon (High)"]["steps_count"], 1)
                self.assertEqual(by_model["Orchestrator (Carbon) · Planner"]["steps_count"], 3)
                self.assertEqual(by_model["Orchestrator (Carbon) · Planner"]["compaction_steps_count"], 1)
                self.assertEqual(by_model["Orchestrator (Carbon) · Planner"]["timed_steps_count"], 2)
                self.assertEqual(by_model["Orchestrator (Carbon) · Planner"]["model_time_s"], 6.0)
                self.assertEqual(by_model["Orchestrator (Carbon) · Planner"]["output_tokens"], 2450)
                self.assertAlmostEqual(
                    by_model["Orchestrator (Carbon) · Planner"]["avg_effective_tps"],
                    round(650 / 6.0, 1),
                    places=1,
                )
                self.assertEqual(by_model["Orchestrator (Carbon) · Executor"]["steps_count"], 2)
                self.assertEqual(by_model["Orchestrator (Carbon) · Executor"]["output_tokens"], 900)
                self.assertEqual(by_model["Orchestrator (Carbon) · Executor"]["avg_effective_tps"], 300.0)
                self.assertEqual(by_model["Subagent · Gemini Flash"]["steps_count"], 1)
                self.assertEqual(by_model["Subagent · Gemini Flash"]["input_tokens"], 2000)
                self.assertEqual(by_model["Subagent · Gemini Flash"]["cache_read_tokens"], 500)
                self.assertEqual(by_model["Subagent · Gemini Flash"]["output_tokens"], 120)
                self.assertFalse(by_model["Subagent · Gemini Flash"]["is_active"])
                self.assertTrue(by_model["Orchestrator (Carbon) · Planner"]["is_active"])
                self.assertFalse(by_model["Orchestrator (Carbon) · Executor"]["is_active"])

                self.assertEqual(
                    sum(bm["total_tokens"] for bm in metrics["by_model"]),
                    metrics["totals"]["total_tokens"],
                )
                self.assertEqual(
                    metrics["totals"]["total_tokens"],
                    metrics["grand_totals"]["total_tokens"],
                )
                self.assertEqual(
                    sum(bm["model_time_s"] for bm in metrics["by_model"]),
                    metrics["totals"]["model_time_s"],
                )
            finally:
                engine.close()

    def test_orchestrator_inferred_without_settings_change_and_enter_plan_mode(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            brain = root / "brain"
            state = root / "state"
            cid = "99999999-9999-9999-9999-999999999999"

            write_jsonl(
                brain / cid / ".system_generated" / "logs" / "transcript_full.jsonl",
                [
                    {
                        "step_index": 0,
                        "type": "USER_INPUT",
                        "created_at": "2026-11-14T07:00:00Z",
                        "content": "Plan something without settings tag",
                    },
                    {
                        "step_index": 1,
                        "type": "PLANNER_RESPONSE",
                        "created_at": "2026-11-14T07:00:01Z",
                        "input_tokens": 5000,
                        "cache_read_tokens": 0,
                        "output_tokens": 100,
                        "content": "",
                        "tool_calls": [{"name": "exit_plan_mode", "args": {"plan": '"Go"'}}],
                    },
                    {
                        "step_index": 2,
                        "type": "SYSTEM_MESSAGE",
                        "created_at": "2026-11-14T07:00:02Z",
                        "content": "Plan mode is off: this turn runs on the execution model.",
                    },
                    {
                        "step_index": 3,
                        "type": "PLANNER_RESPONSE",
                        "created_at": "2026-11-14T07:00:03Z",
                        "input_tokens": 6000,
                        "cache_read_tokens": 0,
                        "output_tokens": 80,
                        "content": "",
                        "tool_calls": [{"name": "enter_plan_mode", "args": {"reason": '"Need design decision"'}}],
                    },
                    {
                        "step_index": 4,
                        "type": "PLANNER_RESPONSE",
                        "created_at": "2026-11-14T07:00:05Z",
                        "input_tokens": 7000,
                        "cache_read_tokens": 0,
                        "output_tokens": 120,
                        "content": "Updated plan.",
                        "tool_calls": [],
                    },
                ],
            )

            engine = MetricsEngine(brain_dir=brain, state_dir=state)
            try:
                metrics = engine.get_metrics(cid)
                self.assertEqual(
                    [s["model_name"] for s in metrics["steps"]],
                    [
                        "Orchestrator · Planner",
                        "Orchestrator · Executor",
                        "Orchestrator · Planner",
                    ],
                )
                self.assertEqual(
                    [s["model_switched"] for s in metrics["steps"]],
                    [False, True, True],
                )
            finally:
                engine.close()

    def test_checkpoint_latest_step_and_hook_isolation(self) -> None:
        def ms(h: int, m: int, s: int) -> int:
            return int(datetime(2026, 11, 14, h, m, s, tzinfo=timezone.utc).timestamp() * 1000)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            brain = root / "brain"
            state = root / "state"
            cid = "conv-ckpt-latest"

            write_jsonl(
                brain / cid / ".system_generated" / "logs" / "transcript_full.jsonl",
                [
                    {
                        "step_index": 0,
                        "type": "USER_INPUT",
                        "created_at": "2026-11-14T07:00:00Z",
                        "content": "<USER_REQUEST>\nInitial ask\n</USER_REQUEST>",
                    },
                    {
                        "step_index": 1,
                        "type": "PLANNER_RESPONSE",
                        "created_at": "2026-11-14T07:00:02Z",
                        "input_tokens": 12000,
                        "cache_read_tokens": 0,
                        "output_tokens": 500,
                        "thinking": "",
                        "content": "Running tools.",
                        "tool_calls": [{"name": "read_file", "args": {"Path": "/tmp/a"}}],
                    },
                    {
                        "step_index": 2,
                        "type": "GENERIC",
                        "created_at": "2026-11-14T07:00:03Z",
                        "content": "x" * 38000,
                    },
                    {
                        "step_index": 3,
                        "type": "PLANNER_RESPONSE",
                        "created_at": "2026-11-14T07:00:05Z",
                        "input_tokens": 2000,
                        "cache_read_tokens": 20500,
                        "output_tokens": 300,
                        "thinking": "",
                        "content": "Context is large.",
                        "tool_calls": [],
                    },
                    {
                        "step_index": 4,
                        "type": "CHECKPOINT",
                        "created_at": "2026-11-14T07:00:10Z",
                        "input_tokens": 1000,
                        "cache_read_tokens": 21800,
                        "output_tokens": 1500,
                        "content": "# Resuming\n<summary>\n" + ("b" * 3800) + "\n</summary>",
                    },
                ],
            )

            write_jsonl(
                state / "conversations" / f"{cid}.hooks.jsonl",
                [
                    {"ts_ms": ms(7, 0, 1), "event": "PreInvocation", "conversation_id": cid},
                    {"ts_ms": ms(7, 0, 2), "event": "PostInvocation", "conversation_id": cid},
                    {"ts_ms": ms(7, 0, 4), "event": "PreInvocation", "conversation_id": cid},
                    {"ts_ms": ms(7, 0, 5), "event": "PostInvocation", "conversation_id": cid},
                    {"ts_ms": ms(7, 0, 9), "event": "PreInvocation", "conversation_id": cid},
                    {"ts_ms": ms(7, 0, 10), "event": "PostInvocation", "conversation_id": cid},
                ],
            )

            engine = MetricsEngine(brain_dir=brain, state_dir=state)
            try:
                metrics = engine.get_metrics(cid)

                steps = metrics["steps"]
                self.assertEqual([s["step_kind"] for s in steps], ["planner", "planner", "checkpoint"])
                ckpt = steps[2]
                self.assertIsNone(ckpt["duration_s"])
                self.assertIsNone(ckpt["effective_tps"])

                self.assertEqual(len(metrics["by_model"]), 1)
                bm = metrics["by_model"][0]
                self.assertEqual(bm["steps_count"], 3)
                self.assertEqual(bm["compaction_steps_count"], 1)
                self.assertEqual(bm["timed_steps_count"], 2)
                self.assertEqual(bm["input_tokens"], 15000)
                self.assertEqual(bm["cache_read_tokens"], 42300)
                self.assertEqual(bm["output_tokens"], 2300)

                self.assertLess(metrics["context"]["current_tokens"], 20000)
                brk = metrics["context"]["breakdown"]
                self.assertGreater(brk["system_tokens"], 0)
                self.assertGreater(brk["summary_tokens"], 0)
                self.assertEqual(brk["tool_tokens"], 0)
                self.assertEqual(brk["model_tokens"], 0)
                self.assertEqual(
                    brk["system_tokens"]
                    + brk["summary_tokens"]
                    + brk["tool_tokens"]
                    + brk["model_tokens"]
                    + brk["user_tokens"],
                    metrics["context"]["current_tokens"],
                )
            finally:
                engine.close()

    def test_multi_phase_orchestrator_compaction_and_roofline_end_to_end(self) -> None:
        """Portable fixture covering Carbon -> Orchestrator Planner/Executor -> CHECKPOINT -> rooflines."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            brain = root / "brain"
            state = root / "state"
            cid = "7e5e5e4e-0000-4000-9000-000000000001"
            t0 = datetime(2026, 11, 14, 15, 0, 0, tzinfo=timezone.utc).timestamp()

            def _iso(ep: float) -> str:
                return datetime.fromtimestamp(ep, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

            tr: list[dict] = [
                {
                    "step_index": 0,
                    "type": "USER_INPUT",
                    "created_at": _iso(t0),
                    "content": (
                        "<USER_REQUEST>\nMulti-phase integration fixture\n</USER_REQUEST>\n"
                        "<USER_SETTINGS_CHANGE>\nThe user changed setting `Model Selection` from None to Gemini 4 Carbon (High). No need to comment.\n</USER_SETTINGS_CHANGE>"
                    ),
                },
                {
                    "step_index": 1,
                    "type": "PLANNER_RESPONSE",
                    "created_at": _iso(t0 + 1),
                    "input_tokens": 5500,
                    "cache_read_tokens": 0,
                    "output_tokens": 200,
                    "thinking": "",
                    "content": "Initial Carbon answer.",
                    "tool_calls": [],
                },
                {
                    "step_index": 2,
                    "type": "USER_INPUT",
                    "created_at": _iso(t0 + 10),
                    "content": (
                        "<USER_REQUEST>\nPlan refactor\n</USER_REQUEST>\n"
                        "<USER_SETTINGS_CHANGE>\nThe user changed setting `Model Selection` from Gemini 4 Carbon (High) to Orchestrator (Carbon). No need to comment.\n</USER_SETTINGS_CHANGE>"
                    ),
                },
            ]
            hk: list[dict] = [
                {"ts_ms": int((t0 + 1) * 1000), "event": "PreInvocation", "conversation_id": cid},
                {"ts_ms": int((t0 + 3) * 1000), "event": "PostInvocation", "conversation_id": cid},
            ]
            idx = 3
            cur = t0 + 15
            # 4 Planner steps (150 tok/s nominal + 2.0s TTFT)
            for out_tok in (100, 300, 600, 1000):
                dur_s = 2.0 + out_tok / 150.0
                tr.append(
                    {
                        "step_index": idx,
                        "type": "PLANNER_RESPONSE",
                        "created_at": _iso(cur),
                        "input_tokens": 1000,
                        "cache_read_tokens": 6000,
                        "output_tokens": out_tok,
                        "thinking": "Thinking...",
                        "content": "Planner step.",
                        "tool_calls": [],
                    }
                )
                hk.append({"ts_ms": int(cur * 1000), "event": "PreInvocation", "conversation_id": cid})
                hk.append({"ts_ms": int((cur + dur_s) * 1000), "event": "PostInvocation", "conversation_id": cid})
                idx += 1
                cur += dur_s + 5

            # Compaction checkpoint + switch to Executor (350 tok/s nominal + 0.7s TTFT)
            tr.append(
                {
                    "step_index": idx,
                    "type": "CHECKPOINT",
                    "created_at": _iso(cur),
                    "input_tokens": 500,
                    "cache_read_tokens": 7000,
                    "output_tokens": 900,
                    "content": "# Compaction\n<summary>\n" + ("s" * 2400) + "\n</summary>",
                }
            )
            idx += 1
            cur += 5
            tr.append(
                {
                    "step_index": idx,
                    "type": "SYSTEM_MESSAGE",
                    "created_at": _iso(cur),
                    "content": "<SYSTEM_MESSAGE>\nPlan mode is off: this turn runs on the execution model.\n</SYSTEM_MESSAGE>",
                }
            )
            idx += 1
            cur += 2
            for out_tok in (150, 400, 800, 1400):
                dur_s = 0.7 + out_tok / 350.0
                tr.append(
                    {
                        "step_index": idx,
                        "type": "PLANNER_RESPONSE",
                        "created_at": _iso(cur),
                        "input_tokens": 800,
                        "cache_read_tokens": 5500,
                        "output_tokens": out_tok,
                        "thinking": "",
                        "content": "Executor step.",
                        "tool_calls": [],
                    }
                )
                hk.append({"ts_ms": int(cur * 1000), "event": "PreInvocation", "conversation_id": cid})
                hk.append({"ts_ms": int((cur + dur_s) * 1000), "event": "PostInvocation", "conversation_id": cid})
                idx += 1
                cur += dur_s + 5

            write_jsonl(brain / cid / ".system_generated" / "logs" / "transcript_full.jsonl", tr)
            write_jsonl(state / "conversations" / f"{cid}.hooks.jsonl", hk)

            engine = MetricsEngine(brain_dir=brain, state_dir=state)
            try:
                metrics = engine.get_metrics(cid)
                self.assertGreaterEqual(metrics["planner_steps_count"], 9)
                self.assertGreater(metrics["context"]["current_tokens"], 5000)
                self.assertTrue(any(s["step_kind"] == "checkpoint" for s in metrics["steps"]))

                brk = metrics["context"]["breakdown"]
                self.assertGreater(brk["summary_tokens"], 0)
                self.assertEqual(
                    brk["system_tokens"]
                    + brk["summary_tokens"]
                    + brk["tool_tokens"]
                    + brk["model_tokens"]
                    + brk["user_tokens"],
                    metrics["context"]["current_tokens"],
                )

                by_m = {bm["model_name"]: bm for bm in metrics["by_model"]}
                self.assertTrue(
                    {
                        "Gemini 4 Carbon (High)",
                        "Orchestrator (Carbon) · Planner",
                        "Orchestrator (Carbon) · Executor",
                    }.issubset(set(by_m))
                )
                self.assertEqual(
                    sum(bm["total_tokens"] for bm in metrics["by_model"]),
                    metrics["totals"]["total_tokens"],
                )

                planner_fit = by_m["Orchestrator (Carbon) · Planner"]["latency_fit"]
                executor_fit = by_m["Orchestrator (Carbon) · Executor"]["latency_fit"]
                self.assertTrue(planner_fit["available"])
                self.assertTrue(executor_fit["available"])
                self.assertGreater(
                    executor_fit["inferred_decode_tps"],
                    planner_fit["inferred_decode_tps"],
                )
                self.assertLess(
                    executor_fit["inferred_ttft_s"],
                    planner_fit["inferred_ttft_s"],
                )
                self.assertGreater(executor_fit["inferred_decode_tps"], 280.0)
                self.assertLess(executor_fit["inferred_decode_tps"], 450.0)
            finally:
                engine.close()

    def test_compact_transcript_truncated_fields_does_not_inflate_thinking(self) -> None:
        """Compact transcript.jsonl with truncated_fields avoids counting omitted visible chars as thinking."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            brain = root / "brain"
            state = root / "state"
            cid = "conv-compact-truncated"

            write_jsonl(
                brain / cid / ".system_generated" / "logs" / "transcript.jsonl",
                [
                    {
                        "step_index": 0,
                        "type": "USER_INPUT",
                        "created_at": "2026-11-15T09:00:00Z",
                        "content": "Truncated compact log test",
                    },
                    {
                        "step_index": 1,
                        "type": "PLANNER_RESPONSE",
                        "created_at": "2026-11-15T09:00:02Z",
                        "input_tokens": 2000,
                        "cache_read_tokens": 3000,
                        "output_tokens": 2000,
                        "thinking": "t" * 380,  # ~100 tokens untruncated
                        "content": "truncated...",
                        "tool_calls": [],
                        "truncated_fields": ["content"],
                    },
                    {
                        "step_index": 2,
                        "type": "PLANNER_RESPONSE",
                        "created_at": "2026-11-15T09:00:10Z",
                        "input_tokens": 500,
                        "cache_read_tokens": 6000,
                        "output_tokens": 1000,
                        "thinking": "t" * 300,
                        "content": "c" * 300,
                        "tool_calls": [],
                        "truncated_fields": ["thinking", "content"],
                    },
                ],
            )

            engine = MetricsEngine(brain_dir=brain, state_dir=state)
            try:
                m = engine.get_metrics(cid)
                s1, s2 = m["steps"]
                # Step 1: content truncated, thinking untruncated -> thinking ~= 100 (NOT 1997!)
                self.assertEqual(s1["est_thinking_tokens"], 100)
                self.assertEqual(s1["est_visible_tokens"], 1900)
                # Step 2: both truncated equally -> ~50/50 split instead of all-thinking
                self.assertEqual(s2["est_thinking_tokens"], 500)
                self.assertEqual(s2["est_visible_tokens"], 500)
            finally:
                engine.close()

    def test_orchestrator_inherit_subagent_uses_base_model_without_inflating_savings(self) -> None:
        """Orchestrator invoking Model='inherit' passes Subagent · Gemini 4 Carbon / Hydrogen, not Orchestrator."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            brain = root / "brain"
            state = root / "state"
            cid_parent = "11111111-aaaa-0000-0000-000000000001"
            cid_plan_sub = "22222222-aaaa-0000-0000-000000000002"
            cid_exec_sub = "33333333-aaaa-0000-0000-000000000003"

            write_jsonl(
                brain / cid_parent / ".system_generated" / "logs" / "transcript_full.jsonl",
                [
                    {
                        "step_index": 0,
                        "type": "USER_INPUT",
                        "created_at": "2026-11-15T10:00:00Z",
                        "content": (
                            "<USER_REQUEST>\nOrchestrator inherit test\n</USER_REQUEST>\n"
                            "<USER_SETTINGS_CHANGE>\nThe user changed setting `Model Selection` from None to Orchestrator (Carbon). No need to comment.\n</USER_SETTINGS_CHANGE>"
                        ),
                    },
                    {
                        "step_index": 1,
                        "type": "PLANNER_RESPONSE",
                        "created_at": "2026-11-15T10:00:01Z",
                        "input_tokens": 1_000_000,
                        "cache_read_tokens": 0,
                        "output_tokens": 100_000,
                        "content": "",
                        "tool_calls": [
                            {"name": "invoke_subagent", "args": {"Role": '"Plan Helper"', "Model": '"inherit"'}},
                            {"name": "exit_plan_mode", "args": {"plan": '"Go"'}},
                        ],
                    },
                    {
                        "step_index": 2,
                        "type": "GENERIC",
                        "created_at": "2026-11-15T10:00:02Z",
                        "content": f"Spawned {cid_plan_sub}",
                    },
                    {
                        "step_index": 3,
                        "type": "GENERIC",
                        "created_at": "2026-11-15T10:00:03Z",
                        "content": "Plan approved.",
                    },
                    {
                        "step_index": 4,
                        "type": "SYSTEM_MESSAGE",
                        "created_at": "2026-11-15T10:00:04Z",
                        "content": "<SYSTEM_MESSAGE>\nPlan mode is off: this turn runs on the execution model.\n</SYSTEM_MESSAGE>",
                    },
                    {
                        "step_index": 5,
                        "type": "PLANNER_RESPONSE",
                        "created_at": "2026-11-15T10:00:05Z",
                        "input_tokens": 1_000_000,
                        "cache_read_tokens": 0,
                        "output_tokens": 100_000,
                        "content": "",
                        "tool_calls": [{"name": "invoke_subagent", "args": {"Role": '"Exec Helper"'}}],
                    },
                    {
                        "step_index": 6,
                        "type": "GENERIC",
                        "created_at": "2026-11-15T10:00:06Z",
                        "content": f"Spawned {cid_exec_sub}",
                    },
                ],
            )
            for scid in (cid_plan_sub, cid_exec_sub):
                write_jsonl(
                    brain / scid / ".system_generated" / "logs" / "transcript_full.jsonl",
                    [
                        {
                            "step_index": 0,
                            "type": "USER_INPUT",
                            "created_at": "2026-11-15T10:00:02Z",
                            "content": "Work",
                        },
                        {
                            "step_index": 1,
                            "type": "PLANNER_RESPONSE",
                            "created_at": "2026-11-15T10:00:03Z",
                            "input_tokens": 1_000_000,
                            "cache_read_tokens": 0,
                            "output_tokens": 100_000,
                            "content": "Done",
                            "tool_calls": [],
                        },
                    ],
                )

            engine = MetricsEngine(brain_dir=brain, state_dir=state, as_of_date="2026-11-15")
            try:
                m = engine.get_metrics(cid_parent)
                sub_by_id = {it["conversation_id"]: it for it in m["subagents"]["items"]}
                self.assertEqual(sub_by_id[cid_plan_sub]["model_name"], "Subagent · Gemini 4 Carbon")
                self.assertEqual(sub_by_id[cid_exec_sub]["model_name"], "Subagent · Gemini 4 Hydrogen")
                # Subagents must NOT increment parent's Orchestrator executor_steps or savings
                orch = m["valuation"]["orchestrator"]
                self.assertEqual(orch["planner_steps"], 1)
                self.assertEqual(orch["executor_steps"], 1)
                self.assertAlmostEqual(orch["savings_usd"], 3.75, places=6)
            finally:
                engine.close()

    def test_nested_subagent_transitive_rollup_and_swarm_workflow_discovery(self) -> None:
        """Parent -> child -> grandchild (via invoke_subagent/swarm/run_workflow) rolls up transitively."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            brain = root / "brain"
            state = root / "state"
            cid_root = "11111111-bbbb-0000-0000-000000000001"
            cid_child = "22222222-bbbb-0000-0000-000000000002"
            cid_grand = "33333333-bbbb-0000-0000-000000000003"
            cid_wf = "44444444-bbbb-0000-0000-000000000004"

            write_jsonl(
                brain / cid_root / ".system_generated" / "logs" / "transcript_full.jsonl",
                [
                    {
                        "step_index": 0,
                        "type": "USER_INPUT",
                        "created_at": "2026-11-15T10:00:00Z",
                        "content": "<USER_REQUEST>\nRoot\n</USER_REQUEST>\n<USER_SETTINGS_CHANGE>\nThe user changed setting `Model Selection` from None to Gemini 3 Flash. No need to comment.\n</USER_SETTINGS_CHANGE>",
                    },
                    {
                        "step_index": 1,
                        "type": "PLANNER_RESPONSE",
                        "created_at": "2026-11-15T10:00:01Z",
                        "input_tokens": 1000,
                        "cache_read_tokens": 0,
                        "output_tokens": 100,
                        "content": "",
                        "tool_calls": [
                            {"name": "invoke_subagent", "args": {"Role": '"Lead"', "Model": '"flash"'}},
                            {"name": "run_workflow", "args": {"Description": '"Audit files"'}},
                        ],
                    },
                    {"step_index": 2, "type": "GENERIC", "created_at": "2026-11-15T10:00:02Z", "content": f"Child {cid_child}"},
                    {"step_index": 3, "type": "GENERIC", "created_at": "2026-11-15T10:00:02Z", "content": f"Workflow {cid_wf}"},
                ],
            )
            write_jsonl(
                brain / cid_child / ".system_generated" / "logs" / "transcript_full.jsonl",
                [
                    {"step_index": 0, "type": "USER_INPUT", "created_at": "2026-11-15T10:00:02Z", "content": "Child"},
                    {
                        "step_index": 1,
                        "type": "PLANNER_RESPONSE",
                        "created_at": "2026-11-15T10:00:03Z",
                        "input_tokens": 500,
                        "cache_read_tokens": 0,
                        "output_tokens": 50,
                        "content": "",
                        "tool_calls": [
                            {"name": "swarm", "args": {"action": "add", "name": "worker", "model": "flash_lite"}}
                        ],
                    },
                    {
                        "step_index": 2,
                        "type": "GENERIC",
                        "created_at": "2026-11-15T10:00:04Z",
                        # Also echo cid_root to confirm parent cycle guard does not loop
                        "content": f"Spawned {cid_grand} under root {cid_root}",
                    },
                ],
            )
            write_jsonl(
                brain / cid_grand / ".system_generated" / "logs" / "transcript_full.jsonl",
                [
                    {"step_index": 0, "type": "USER_INPUT", "created_at": "2026-11-15T10:00:04Z", "content": "Worker"},
                    {
                        "step_index": 1,
                        "type": "PLANNER_RESPONSE",
                        "created_at": "2026-11-15T10:00:05Z",
                        "input_tokens": 300,
                        "cache_read_tokens": 0,
                        "output_tokens": 30,
                        "content": "Done",
                        "tool_calls": [],
                    },
                ],
            )
            write_jsonl(
                brain / cid_wf / ".system_generated" / "logs" / "transcript_full.jsonl",
                [
                    {"step_index": 0, "type": "USER_INPUT", "created_at": "2026-11-15T10:00:04Z", "content": "Workflow"},
                    {
                        "step_index": 1,
                        "type": "PLANNER_RESPONSE",
                        "created_at": "2026-11-15T10:00:05Z",
                        "input_tokens": 400,
                        "cache_read_tokens": 0,
                        "output_tokens": 40,
                        "content": "WF done",
                        "tool_calls": [],
                    },
                ],
            )

            engine = MetricsEngine(brain_dir=brain, state_dir=state)
            try:
                m = engine.get_metrics(cid_root)
                self.assertEqual(m["subagents"]["count"], 3)
                by_id = {it["conversation_id"]: it for it in m["subagents"]["items"]}
                self.assertEqual(set(by_id), {cid_child, cid_wf, cid_grand})
                self.assertEqual(by_id[cid_grand]["role"], "worker")
                self.assertEqual(by_id[cid_grand]["model_name"], "Subagent · Gemini Flash-Lite")
                self.assertEqual(by_id[cid_wf]["role"], "Audit files")
                self.assertEqual(m["subagents"]["totals"]["output_tokens"], 50 + 30 + 40)
                self.assertEqual(m["grand_totals"]["output_tokens"], 100 + 50 + 30 + 40)

                convs = engine.list_conversations()
                c_map = {c["conversation_id"]: c for c in convs["conversations"]}
                self.assertFalse(c_map[cid_root]["is_subagent"])
                self.assertTrue(c_map[cid_child]["is_subagent"])
                self.assertTrue(c_map[cid_grand]["is_subagent"])
                self.assertEqual(c_map[cid_grand]["parent_id"], cid_child)
            finally:
                engine.close()

    def test_error_and_canceled_transcript_step_guards(self) -> None:
        """Zero-token error/cancel steps do not trigger fake compaction or drop context; token-bearing ones stay untimed."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            brain = root / "brain"
            state = root / "state"
            cid = "11111111-eeee-0000-0000-000000000001"

            write_jsonl(
                brain / cid / ".system_generated" / "logs" / "transcript_full.jsonl",
                [
                    {
                        "step_index": 0,
                        "type": "USER_INPUT",
                        "created_at": "2026-11-15T10:00:00Z",
                        "content": "<USER_REQUEST>\nGuard test\n</USER_REQUEST>\n<USER_SETTINGS_CHANGE>\nThe user changed setting `Model Selection` from None to Gemini 4 Carbon (High).\n</USER_SETTINGS_CHANGE>",
                    },
                    {
                        "step_index": 1,
                        "type": "PLANNER_RESPONSE",
                        "status": "DONE",
                        "created_at": "2026-11-15T10:00:01Z",
                        "input_tokens": 50000,
                        "cache_read_tokens": 0,
                        "output_tokens": 300,
                        "content": "Baseline step.",
                        "tool_calls": [],
                    },
                    {
                        "step_index": 2,
                        "type": "ERROR_MESSAGE",
                        "created_at": "2026-11-15T10:00:10Z",
                        "content": "Transient upstream error",
                    },
                    {
                        "step_index": 3,
                        "type": "PLANNER_RESPONSE",
                        "status": "ERROR",
                        "created_at": "2026-11-15T10:00:15Z",
                        "input_tokens": 0,
                        "cache_read_tokens": 0,
                        "output_tokens": 0,
                        "content": "",
                        "tool_calls": [],
                    },
                    {
                        "step_index": 4,
                        "type": "CHECKPOINT",
                        "status": "CANCELED",
                        "created_at": "2026-11-15T10:00:20Z",
                        "input_tokens": 0,
                        "cache_read_tokens": 0,
                        "output_tokens": 0,
                        "content": "",
                    },
                    {
                        "step_index": 5,
                        "type": "PLANNER_RESPONSE",
                        "status": "CANCELED",
                        "created_at": "2026-11-15T10:00:25Z",
                        "input_tokens": 0,
                        "cache_read_tokens": 0,
                        "output_tokens": 0,
                        "content": "",
                        "tool_calls": [],
                    },
                    {
                        "step_index": 6,
                        "type": "PLANNER_RESPONSE",
                        "status": "CANCELED",
                        "created_at": "2026-11-15T10:00:30Z",
                        "input_tokens": 2000,
                        "cache_read_tokens": 48000,
                        "output_tokens": 40,
                        "content": "partial canceled output",
                        "tool_calls": [{"name": "read_file", "args": {"Path": "/tmp/x"}}],
                    },
                    {
                        "step_index": 7,
                        "type": "PLANNER_RESPONSE",
                        "status": "DONE",
                        "created_at": "2026-11-15T10:00:40Z",
                        "input_tokens": 2500,
                        "cache_read_tokens": 48000,
                        "output_tokens": 200,
                        "content": "Recovered reply.",
                        "tool_calls": [],
                    },
                ],
            )

            engine = MetricsEngine(brain_dir=brain, state_dir=state)
            try:
                m = engine.get_metrics(cid)
                # 0-token error/cancel steps and canceled checkpoint are skipped -> 3 steps (#1 DONE, #6 CANCELED w/ tokens, #7 DONE)
                self.assertEqual(m["planner_steps_count"], 3)
                self.assertEqual(m["totals"]["compacted_count"], 0)
                self.assertFalse(any(s["compacted"] for s in m["steps"]))
                self.assertEqual(m["context"]["current_tokens"], 50500)
                self.assertEqual(m["totals"]["output_tokens"], 540)
                # Token-bearing canceled step stays untimed and never leaks pending tools
                s_canceled = m["steps"][1]
                self.assertEqual(s_canceled["step_index"], 6)
                self.assertIsNone(s_canceled["duration_s"])
                self.assertIsNone(s_canceled["effective_tps"])
                self.assertEqual(s_canceled["tool_names"], [])
            finally:
                engine.close()

    def test_humanize_and_normalize_model_names(self) -> None:
        cases = [
            ("gemini-4-hydrogen-tiered-high", "Gemini 4 Hydrogen (High)"),
            ("gemini-4-carbon-tiered-high", "Gemini 4 Carbon (High)"),
            ("gemini-4-neon-tiered-high", "Gemini 4 Neon (High)"),
            ("gemini-4-neon-tiered-xhigh", "Gemini 4 Neon (XHigh)"),
            ("neon", "Gemini 4 Neon"),
            ("gemini-helium", "Gemini Helium"),
            ("gemini-helium-high", "Gemini Helium (High)"),
            ("gemini-helium-xhigh", "Gemini Helium (XHigh)"),
            ("gemini-helium-minimal", "Gemini Helium (Minimal)"),
            ("gemini-helium-extra-high", "Gemini Helium (XHigh)"),
            ("gemini-helium-extra", "Gemini Helium (Extra)"),
            ("gemini-helium-tiered-high", "Gemini Helium (High)"),
            ("gemini-4-helium-tiered-xhigh", "Gemini 4 Helium (XHigh)"),
            ("helium", "Gemini Helium"),
            ("Gemini Helium (High)", "Gemini Helium (High)"),
            ("gemini-pro-orchestrator-helium", "Orchestrator (Helium)"),
            ("Executor · gemini-helium-high", "Executor · Gemini Helium (High)"),
            ("gemini-3.1-pro-tiered-high", "Gemini 3.1 Pro (High)"),
            ("gemini-3.1-pro-preview", "Gemini 3.1 Pro Preview"),
            ("gemini-3-flash-tiered-low", "Gemini 3 Flash (Low)"),
            ("claude-sonnet-4-6", "Claude Sonnet 4.6"),
            ("claude-sonnet-5-5-medium", "Claude Sonnet 5.5 (Medium)"),
            ("claude-opus-4-6-thinking", "Claude Opus 4.6 (Thinking)"),
            ("claude-opus-5-5-high", "Claude Opus 5.5 (High)"),
            ("gpt-oss-120b-medium", "GPT-OSS 120B (Medium)"),
            ("claude-3-5-sonnet-20241022", "Claude 3.5 Sonnet"),
            ("flash_lite", "Gemini Flash-Lite"),
            ("pro", "Gemini Pro"),
            ("Gemini 4 Carbon (High)", "Gemini 4 Carbon (High)"),
            ("Orchestrator (Carbon) · Planner", "Orchestrator (Carbon) · Planner"),
            ("Planner · gemini-4-neon-high", "Planner · Gemini 4 Neon (High)"),
            ("Executor · gemini-4-hydrogen-medium", "Executor · Gemini 4 Hydrogen (Medium)"),
            ("Planner · Planner · gemini-4-neon", "Planner · Gemini 4 Neon"),
            ("unknown", "unknown"),
            ("auto", "auto"),
        ]
        for raw, expected in cases:
            self.assertEqual(humanize_model_name(raw), expected, raw)

        self.assertEqual(
            normalize_step_model("gemini-4-hydrogen-tiered-high", is_subagent=True),
            "Subagent · Gemini 4 Hydrogen (High)",
        )
        self.assertEqual(
            normalize_step_model("Planner · Gemini 4 Neon (High)", is_subagent=True),
            "Subagent · Gemini 4 Neon (High)",
        )
        self.assertEqual(
            normalize_step_model("Executor · Claude Sonnet 4.6", is_subagent=True),
            "Subagent · Claude Sonnet 4.6",
        )
        self.assertEqual(
            normalize_step_model("Orchestrator (Carbon) · Executor", is_subagent=True),
            "Subagent · Gemini 4 Hydrogen",
        )
        self.assertEqual(
            normalize_step_model("Orchestrator (Neon) · Planner", is_subagent=True),
            "Subagent · Gemini 4 Neon",
        )
        self.assertEqual(
            normalize_step_model("gemini-helium-xhigh", is_subagent=True),
            "Subagent · Gemini Helium (XHigh)",
        )
        self.assertEqual(
            normalize_step_model("Orchestrator (Helium) · Planner", is_subagent=True),
            "Subagent · Gemini Helium",
        )
        self.assertEqual(
            normalize_step_model("Gemini Helium (Orchestrator)", is_subagent=True),
            "Subagent · Gemini Helium",
        )
        self.assertEqual(
            normalize_step_model("gemini-pro-orchestrator-helium", is_subagent=True),
            "Subagent · Gemini Helium",
        )
        self.assertEqual(
            normalize_step_model("Subagent · gemini-4-hydrogen-tiered-high", is_subagent=True),
            "Subagent · Gemini 4 Hydrogen (High)",
        )
        self.assertEqual(normalize_step_model("unknown", is_subagent=True), "unknown")
        self.assertEqual(normalize_step_model("auto", is_subagent=True), "auto")

    def test_subagent_hook_model_slug_normalized_and_warm_restarted(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            brain = root / "brain"
            state = root / "state"
            cid_parent = "11111111-cccc-0000-0000-000000000001"
            cid_sub = "22222222-cccc-0000-0000-000000000002"

            t0 = int(datetime(2026, 11, 16, 10, 0, 0, tzinfo=timezone.utc).timestamp() * 1000)

            write_jsonl(
                brain / cid_parent / ".system_generated" / "logs" / "transcript_full.jsonl",
                [
                    {
                        "step_index": 0,
                        "type": "USER_INPUT",
                        "created_at": "2026-11-16T10:00:00Z",
                        "content": "<USER_REQUEST>\nDelegate work\n</USER_REQUEST>\n<USER_SETTINGS_CHANGE>\nThe user changed setting `Model Selection` from None to Gemini 4 Carbon (High). No need to comment.\n</USER_SETTINGS_CHANGE>",
                    },
                    {
                        "step_index": 1,
                        "type": "PLANNER_RESPONSE",
                        "created_at": "2026-11-16T10:00:01Z",
                        "input_tokens": 10000,
                        "cache_read_tokens": 0,
                        "output_tokens": 100,
                        "content": "",
                        "tool_calls": [
                            {"name": "invoke_subagent", "args": {"Role": '"Helper"'}}
                        ],
                    },
                    {
                        "step_index": 2,
                        "type": "GENERIC",
                        "created_at": "2026-11-16T10:00:02Z",
                        "content": f"Spawned {cid_sub}",
                    },
                ],
            )
            write_jsonl(
                brain / cid_sub / ".system_generated" / "logs" / "transcript_full.jsonl",
                [
                    {
                        "step_index": 0,
                        "type": "USER_INPUT",
                        "created_at": "2026-11-16T10:00:02Z",
                        "content": "Execute subtask",
                    },
                    {
                        "step_index": 1,
                        "type": "PLANNER_RESPONSE",
                        "created_at": "2026-11-16T10:00:03Z",
                        "input_tokens": 5000,
                        "cache_read_tokens": 0,
                        "output_tokens": 200,
                        "content": "Subtask complete.",
                        "tool_calls": [],
                    },
                ],
            )
            write_jsonl(
                state / "conversations" / f"{cid_sub}.hooks.jsonl",
                [
                    {
                        "ts_ms": t0 + 3000,
                        "event": "PreInvocation",
                        "conversation_id": cid_sub,
                        "model_name": "gemini-4-hydrogen-tiered-high",
                    },
                    {
                        "ts_ms": t0 + 5000,
                        "event": "PostInvocation",
                        "conversation_id": cid_sub,
                        "model_name": "gemini-4-hydrogen-tiered-high",
                    },
                ],
            )

            eng1 = MetricsEngine(brain_dir=brain, state_dir=state)
            try:
                sub_m = eng1.get_metrics(cid_sub)
                self.assertEqual(sub_m["model_name"], "Subagent · Gemini 4 Hydrogen (High)")
                self.assertEqual(
                    sub_m["steps"][0]["model_name"],
                    "Subagent · Gemini 4 Hydrogen (High)",
                )
                self.assertEqual(
                    [bm["model_name"] for bm in sub_m["by_model"]],
                    ["Subagent · Gemini 4 Hydrogen (High)"],
                )
                self.assertEqual(sub_m["by_model"][0]["valuation"]["status"], "priced")

                parent_m = eng1.get_metrics(cid_parent)
                self.assertEqual(
                    parent_m["subagents"]["items"][0]["model_name"],
                    "Subagent · Gemini 4 Hydrogen (High)",
                )

                all_m = eng1.get_metrics(ALL_CONVERSATIONS_ID, window="all")
                self.assertEqual(
                    {bm["model_name"] for bm in all_m["by_model"]},
                    {"Gemini 4 Carbon (High)", "Subagent · Gemini 4 Hydrogen (High)"},
                )
            finally:
                eng1.close()

            eng2 = MetricsEngine(brain_dir=brain, state_dir=state)
            try:
                all_m2 = eng2.get_metrics(ALL_CONVERSATIONS_ID, window="all")
                self.assertEqual(eng2._transcript_open_count, 0)
                self.assertEqual(
                    {bm["model_name"] for bm in all_m2["by_model"]},
                    {"Gemini 4 Carbon (High)", "Subagent · Gemini 4 Hydrogen (High)"},
                )
            finally:
                eng2.close()

    def test_conversation_by_model_includes_subagent_tokens_timing_scatter_and_valuation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            brain = root / "brain"
            state = root / "state"
            cid_parent = "11111111-dddd-0000-0000-000000000001"
            cid_sub1 = "22222222-dddd-0000-0000-000000000002"
            cid_sub2 = "33333333-dddd-0000-0000-000000000003"
            cid_grand = "44444444-dddd-0000-0000-000000000004"

            base_ts = int(datetime(2026, 11, 16, 12, 0, 0, tzinfo=timezone.utc).timestamp())

            def iso(offset_s: int) -> str:
                return datetime.fromtimestamp(base_ts + offset_s, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

            def ms(offset_s: float) -> int:
                return int((base_ts + offset_s) * 1000)

            write_jsonl(
                brain / cid_parent / ".system_generated" / "logs" / "transcript_full.jsonl",
                [
                    {
                        "step_index": 0,
                        "type": "USER_INPUT",
                        "created_at": iso(0),
                        "content": "<USER_REQUEST>\nCoordinate subagents\n</USER_REQUEST>\n<USER_SETTINGS_CHANGE>\nThe user changed setting `Model Selection` from None to Gemini 4 Carbon (High). No need to comment.\n</USER_SETTINGS_CHANGE>",
                    },
                    {
                        "step_index": 1,
                        "type": "PLANNER_RESPONSE",
                        "created_at": iso(1),
                        "input_tokens": 10000,
                        "cache_read_tokens": 0,
                        "output_tokens": 200,
                        "content": "",
                        "tool_calls": [
                            {"name": "invoke_subagent", "args": {"Role": '"Researcher A"', "Model": '"flash"'}},
                            {"name": "invoke_subagent", "args": {"Role": '"Researcher B"', "Model": '"flash"'}},
                        ],
                    },
                    {
                        "step_index": 2,
                        "type": "GENERIC",
                        "created_at": iso(3),
                        "content": f"Created At: {iso(3)}\nCompleted At: {iso(4)}\nLaunched {cid_sub1}\n",
                    },
                    {
                        "step_index": 3,
                        "type": "GENERIC",
                        "created_at": iso(3),
                        "content": f"Created At: {iso(3)}\nCompleted At: {iso(4)}\nLaunched {cid_sub2}\n",
                    },
                ],
            )
            write_jsonl(
                state / "conversations" / f"{cid_parent}.hooks.jsonl",
                [
                    {"ts_ms": ms(1), "event": "PreInvocation", "conversation_id": cid_parent},
                    {"ts_ms": ms(4), "event": "PostInvocation", "conversation_id": cid_parent},
                ],
            )

            # Subagent 1: 3 warm timed steps on Flash, spawns grandchild also on Flash
            write_jsonl(
                brain / cid_sub1 / ".system_generated" / "logs" / "transcript_full.jsonl",
                [
                    {"step_index": 0, "type": "USER_INPUT", "created_at": iso(5), "content": "Subtask A"},
                    {
                        "step_index": 1,
                        "type": "PLANNER_RESPONSE",
                        "created_at": iso(6),
                        "input_tokens": 1000,
                        "cache_read_tokens": 4000,
                        "output_tokens": 200,
                        "content": "",
                        "tool_calls": [{"name": "invoke_subagent", "args": {"Role": '"Nested Helper"', "Model": '"flash"'}}],
                    },
                    {
                        "step_index": 2,
                        "type": "GENERIC",
                        "created_at": iso(8),
                        "content": f"Created At: {iso(8)}\nCompleted At: {iso(9)}\nLaunched {cid_grand}\n",
                    },
                    {
                        "step_index": 3,
                        "type": "PLANNER_RESPONSE",
                        "created_at": iso(12),
                        "input_tokens": 1000,
                        "cache_read_tokens": 5000,
                        "output_tokens": 600,
                        "content": "Part 2",
                        "tool_calls": [],
                    },
                    {
                        "step_index": 4,
                        "type": "PLANNER_RESPONSE",
                        "created_at": iso(20),
                        "input_tokens": 1000,
                        "cache_read_tokens": 6000,
                        "output_tokens": 1000,
                        "content": "Part 3",
                        "tool_calls": [],
                    },
                ],
            )
            write_jsonl(
                state / "conversations" / f"{cid_sub1}.hooks.jsonl",
                [
                    {"ts_ms": ms(6), "event": "PreInvocation", "conversation_id": cid_sub1},
                    {"ts_ms": ms(9), "event": "PostInvocation", "conversation_id": cid_sub1},
                    {"ts_ms": ms(12), "event": "PreInvocation", "conversation_id": cid_sub1},
                    {"ts_ms": ms(16), "event": "PostInvocation", "conversation_id": cid_sub1},
                    {"ts_ms": ms(20), "event": "PreInvocation", "conversation_id": cid_sub1},
                    {"ts_ms": ms(26), "event": "PostInvocation", "conversation_id": cid_sub1},
                ],
            )

            # Subagent 2: 2 warm timed steps on Flash (gives 5+ warm steps total -> roofline available)
            write_jsonl(
                brain / cid_sub2 / ".system_generated" / "logs" / "transcript_full.jsonl",
                [
                    {"step_index": 0, "type": "USER_INPUT", "created_at": iso(30), "content": "Subtask B"},
                    {
                        "step_index": 1,
                        "type": "PLANNER_RESPONSE",
                        "created_at": iso(31),
                        "input_tokens": 1200,
                        "cache_read_tokens": 4800,
                        "output_tokens": 400,
                        "content": "B step 1",
                        "tool_calls": [],
                    },
                    {
                        "step_index": 2,
                        "type": "PLANNER_RESPONSE",
                        "created_at": iso(40),
                        "input_tokens": 1200,
                        "cache_read_tokens": 5200,
                        "output_tokens": 800,
                        "content": "B step 2",
                        "tool_calls": [],
                    },
                ],
            )
            write_jsonl(
                state / "conversations" / f"{cid_sub2}.hooks.jsonl",
                [
                    {"ts_ms": ms(31), "event": "PreInvocation", "conversation_id": cid_sub2},
                    {"ts_ms": ms(34), "event": "PostInvocation", "conversation_id": cid_sub2},
                    {"ts_ms": ms(40), "event": "PreInvocation", "conversation_id": cid_sub2},
                    {"ts_ms": ms(47), "event": "PostInvocation", "conversation_id": cid_sub2},
                ],
            )

            # Grandchild: 1 timed step on Flash (shares exact same model name as its parent subagent)
            write_jsonl(
                brain / cid_grand / ".system_generated" / "logs" / "transcript_full.jsonl",
                [
                    {"step_index": 0, "type": "USER_INPUT", "created_at": iso(50), "content": "Nested task"},
                    {
                        "step_index": 1,
                        "type": "PLANNER_RESPONSE",
                        "created_at": iso(51),
                        "input_tokens": 800,
                        "cache_read_tokens": 3200,
                        "output_tokens": 300,
                        "content": "Nested done",
                        "tool_calls": [],
                    },
                ],
            )
            write_jsonl(
                state / "conversations" / f"{cid_grand}.hooks.jsonl",
                [
                    {"ts_ms": ms(51), "event": "PreInvocation", "conversation_id": cid_grand},
                    {"ts_ms": ms(53.5), "event": "PostInvocation", "conversation_id": cid_grand},
                ],
            )

            eng1 = MetricsEngine(brain_dir=brain, state_dir=state, as_of_date="2026-11-16")
            try:
                m_parent = eng1.get_metrics(cid_parent)
                self.assertEqual(m_parent["planner_steps_count"], 1)
                self.assertEqual(m_parent["subagents"]["count"], 3)

                self.assertEqual(
                    [bm["model_name"] for bm in m_parent["by_model"]],
                    ["Gemini 4 Carbon (High)", "Subagent · Gemini Flash"],
                )
                by_m = {bm["model_name"]: bm for bm in m_parent["by_model"]}
                flash_bm = by_m["Subagent · Gemini Flash"]
                self.assertFalse(flash_bm["is_active"])
                self.assertEqual(flash_bm["steps_count"], 6)
                self.assertEqual(flash_bm["timed_steps_count"], 6)
                self.assertEqual(flash_bm["input_tokens"], 1000 * 3 + 1200 * 2 + 800)
                self.assertEqual(flash_bm["cache_read_tokens"], 4000 + 5000 + 6000 + 4800 + 5200 + 3200)
                self.assertEqual(flash_bm["output_tokens"], 200 + 600 + 1000 + 400 + 800 + 300)
                # Inference time: sub1 (2s + 4s + 6s) + sub2 (3s + 7s) + grand (2.5s) = 24.5s
                self.assertAlmostEqual(flash_bm["inference_time_s"], 24.5, places=2)
                self.assertAlmostEqual(flash_bm["model_time_s"], 24.5, places=2)
                self.assertAlmostEqual(flash_bm["tool_time_s"], 1.0, places=2)
                self.assertTrue(flash_bm["latency_fit"]["available"])
                self.assertIsNotNone(flash_bm["est_total_delay_s"])
                self.assertEqual(len(flash_bm["scatter_steps"]), 6)
                self.assertEqual(
                    {ss["conv_id"] for ss in flash_bm["scatter_steps"]},
                    {cid_sub1, cid_sub2, cid_grand},
                )
                self.assertEqual(flash_bm["latest_step"]["conv_id"], cid_grand)
                self.assertEqual(flash_bm["latest_step"]["conv_title"], "Nested Helper")

                # Totals equal sum across by_model and match grand_totals without double-counting
                self.assertEqual(m_parent["totals"]["steps_count"], 7)
                self.assertEqual(
                    sum(bm["total_tokens"] for bm in m_parent["by_model"]),
                    m_parent["totals"]["total_tokens"],
                )
                self.assertEqual(
                    m_parent["totals"]["total_tokens"],
                    m_parent["grand_totals"]["total_tokens"],
                )
                self.assertAlmostEqual(
                    sum(bm["model_time_s"] for bm in m_parent["by_model"]),
                    m_parent["totals"]["model_time_s"],
                    places=2,
                )

                # Valuation includes subagent model in by_model without double-counting own/subagents/total
                val = m_parent["valuation"]
                self.assertIn("Subagent · Gemini Flash", val["by_model"])
                self.assertIn("Subagent · Gemini Flash", val["windows"]["total"]["by_model"])
                self.assertAlmostEqual(
                    val["own"]["cost_usd"] + val["subagents"]["cost_usd"],
                    val["cost_usd"],
                    places=6,
                )
                self.assertAlmostEqual(
                    val["by_model"]["Subagent · Gemini Flash"]["cost_usd"],
                    val["subagents"]["cost_usd"],
                    places=6,
                )

                # Selecting subagent 1 directly merges its own Flash steps with grandchild's Flash steps into 1 row
                m_sub1 = eng1.get_metrics(cid_sub1)
                self.assertEqual(len(m_sub1["by_model"]), 1)
                self.assertEqual(m_sub1["by_model"][0]["model_name"], "Subagent · Gemini Flash")
                self.assertTrue(m_sub1["by_model"][0]["is_active"])
                self.assertEqual(m_sub1["by_model"][0]["steps_count"], 4)
                self.assertEqual(m_sub1["planner_steps_count"], 3)
                self.assertEqual(m_sub1["totals"]["steps_count"], 4)
                self.assertEqual(
                    m_sub1["totals"]["total_tokens"],
                    m_sub1["grand_totals"]["total_tokens"],
                )
                self.assertAlmostEqual(
                    m_sub1["valuation"]["own"]["cost_usd"] + m_sub1["valuation"]["subagents"]["cost_usd"],
                    m_sub1["valuation"]["cost_usd"],
                    places=6,
                )
            finally:
                eng1.close()

            # Warm restart keeps subagents dehydrated while still rolling up by_model from SQLite
            eng2 = MetricsEngine(brain_dir=brain, state_dir=state, as_of_date="2026-11-16")
            try:
                m_warm = eng2.get_metrics(cid_parent)
                self.assertEqual(eng2._transcript_open_count, 1)
                self.assertFalse(eng2._conversations[cid_sub1].hydrated)
                self.assertFalse(eng2._conversations[cid_sub2].hydrated)
                self.assertFalse(eng2._conversations[cid_grand].hydrated)
                self.assertEqual(
                    [bm["model_name"] for bm in m_warm["by_model"]],
                    ["Gemini 4 Carbon (High)", "Subagent · Gemini Flash"],
                )
                self.assertEqual(m_warm["by_model"][1]["steps_count"], 6)
                self.assertAlmostEqual(m_warm["by_model"][1]["model_time_s"], 24.5, places=2)
                self.assertEqual(len(m_warm["by_model"][1]["scatter_steps"]), 6)
                self.assertEqual(
                    m_warm["totals"]["total_tokens"],
                    m_warm["grand_totals"]["total_tokens"],
                )

                # Even if dehydrated in-memory subagent counters are stale/zero, conv_model_totals keeps subagent rollup accurate
                for scid in (cid_sub1, cid_sub2, cid_grand):
                    sc = eng2._conversations[scid]
                    sc.summary_steps_count = 0
                    sc.own_input_tokens = 0
                    sc.own_cache_read_tokens = 0
                    sc.own_output_tokens = 0
                    sc.own_est_thinking_tokens = 0
                    sc.own_est_visible_tokens = 0
                m_stale = eng2.get_metrics(cid_parent)
                self.assertEqual(
                    m_stale["totals"]["total_tokens"],
                    m_stale["grand_totals"]["total_tokens"],
                )
                self.assertEqual(
                    sum(it["planner_steps_count"] for it in m_stale["subagents"]["items"]),
                    6,
                )
                self.assertGreater(m_stale["subagents"]["totals"]["total_tokens"], 0)
                eng2._convs_cache = None
                convs_by_id = {c["conversation_id"]: c for c in eng2.list_conversations()["conversations"]}
                self.assertEqual(convs_by_id[cid_sub1]["planner_steps_count"], 3)
            finally:
                eng2.close()

    def test_per_step_model_orchestrator_handoff_isolation_and_subagent_inherit(self) -> None:
        """Per-step `model` attributes Planner/Executor/Direct/Subagent separately with isolated rooflines."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            brain = root / "brain"
            state = root / "state"
            cid = "11111111-ffff-0000-0000-000000000001"
            sub_inherit_id = "22222222-ffff-0000-0000-000000000002"
            sub_own_id = "33333333-ffff-0000-0000-000000000003"

            t0 = datetime(2026, 11, 20, 10, 0, 0, tzinfo=timezone.utc).timestamp()

            def _iso(ep: float) -> str:
                return datetime.fromtimestamp(ep, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

            tr: list[dict] = [
                {
                    "step_index": 0,
                    "type": "USER_INPUT",
                    "created_at": _iso(t0),
                    "content": "<USER_REQUEST>\nImplement feature\n</USER_REQUEST>\n<USER_SETTINGS_CHANGE>\nThe user changed setting `Model Selection` from None to Gemini 4 Neon (High). No need to comment.\n</USER_SETTINGS_CHANGE>",
                },
                {
                    "step_index": 1,
                    "type": "PLANNER_RESPONSE",
                    "created_at": _iso(t0 + 1),
                    "model": "gemini-4-neon-high",
                    "input_tokens": 5000,
                    "cache_read_tokens": 0,
                    "output_tokens": 150,
                    "thinking": "Exploring...",
                    "content": "",
                    "tool_calls": [],
                },
                {
                    "step_index": 2,
                    "type": "PLANNER_RESPONSE",
                    "created_at": _iso(t0 + 4),
                    "model": "gemini-4-neon-high",
                    "input_tokens": 5200,
                    "cache_read_tokens": 0,
                    "output_tokens": 200,
                    "thinking": "Planning...",
                    "content": "",
                    "tool_calls": [{"name": "exit_plan_mode", "args": {"plan": '"Step 1"'}}],
                },
                {
                    "step_index": 3,
                    "type": "GENERIC",
                    "created_at": _iso(t0 + 6),
                    "content": f"Created At: {_iso(t0 + 6)}\nCompleted At: {_iso(t0 + 7)}\nApproved.",
                },
                {
                    "step_index": 4,
                    "type": "SYSTEM_MESSAGE",
                    "created_at": _iso(t0 + 8),
                    "content": "<SYSTEM_MESSAGE>\nPlan mode is off: this turn runs on the execution model.\n</SYSTEM_MESSAGE>",
                },
                {
                    "step_index": 5,
                    "type": "PLANNER_RESPONSE",
                    "created_at": _iso(t0 + 9),
                    "model": "claude-sonnet-4-6",
                    "input_tokens": 5400,
                    "cache_read_tokens": 0,
                    "output_tokens": 300,
                    "content": "",
                    "tool_calls": [
                        {"name": "invoke_subagent", "args": {"Role": '"Inherited Worker"', "Model": '"inherit"'}},
                        {"name": "invoke_subagent", "args": {"Role": '"Explicit Worker"', "Model": '"inherit"'}},
                    ],
                },
                {
                    "step_index": 6,
                    "type": "GENERIC",
                    "created_at": _iso(t0 + 10),
                    "content": f"Created At: {_iso(t0 + 10)}\nCompleted At: {_iso(t0 + 11)}\nSpawned {sub_inherit_id}",
                },
                {
                    "step_index": 7,
                    "type": "GENERIC",
                    "created_at": _iso(t0 + 11),
                    "content": f"Created At: {_iso(t0 + 11)}\nCompleted At: {_iso(t0 + 12)}\nSpawned {sub_own_id}",
                },
                {
                    "step_index": 8,
                    "type": "PLANNER_RESPONSE",
                    "created_at": _iso(t0 + 13),
                    "model": "claude-sonnet-4-6",
                    "input_tokens": 5600,
                    "cache_read_tokens": 0,
                    "output_tokens": 120,
                    "content": "",
                    "tool_calls": [{"name": "enter_plan_mode", "args": {"reason": '"Need review"'}}],
                },
                {
                    "step_index": 9,
                    "type": "SYSTEM_MESSAGE",
                    "created_at": _iso(t0 + 14),
                    "content": "[plan review due]",
                },
                {
                    "step_index": 10,
                    "type": "PLANNER_RESPONSE",
                    "created_at": _iso(t0 + 15),
                    "model": "gemini-4-neon-high",
                    "input_tokens": 5800,
                    "cache_read_tokens": 0,
                    "output_tokens": 180,
                    "content": "Plan revised.",
                    "tool_calls": [],
                },
                {
                    "step_index": 11,
                    "type": "USER_INPUT",
                    "created_at": _iso(t0 + 20),
                    "content": "<USER_REQUEST>\nDirect question on Sonnet\n</USER_REQUEST>\n<USER_SETTINGS_CHANGE>\nThe user changed setting `Model Selection` from Gemini 4 Neon (High) to Claude Sonnet 4.6. No need to comment.\n</USER_SETTINGS_CHANGE>",
                },
                {
                    "step_index": 12,
                    "type": "PLANNER_RESPONSE",
                    "created_at": _iso(t0 + 21),
                    "model": "claude-sonnet-4-6",
                    "input_tokens": 6000,
                    "cache_read_tokens": 0,
                    "output_tokens": 140,
                    "content": "Direct Sonnet answer.",
                    "tool_calls": [],
                },
            ]
            write_jsonl(brain / cid / ".system_generated" / "logs" / "transcript_full.jsonl", tr)

            # Inherited subagent with no `model` on its step falls back to parent Executor's Sonnet
            write_jsonl(
                brain / sub_inherit_id / ".system_generated" / "logs" / "transcript_full.jsonl",
                [
                    {"step_index": 0, "type": "USER_INPUT", "created_at": _iso(t0 + 10), "content": "Subtask 1"},
                    {
                        "step_index": 1,
                        "type": "PLANNER_RESPONSE",
                        "created_at": _iso(t0 + 10.5),
                        "input_tokens": 1000,
                        "cache_read_tokens": 0,
                        "output_tokens": 50,
                        "content": "Sub 1 done.",
                        "tool_calls": [],
                    },
                ],
            )
            # Child subagent with its own `model` uses its own model over any fallback
            write_jsonl(
                brain / sub_own_id / ".system_generated" / "logs" / "transcript_full.jsonl",
                [
                    {"step_index": 0, "type": "USER_INPUT", "created_at": _iso(t0 + 11), "content": "Subtask 2"},
                    {
                        "step_index": 1,
                        "type": "PLANNER_RESPONSE",
                        "created_at": _iso(t0 + 11.5),
                        "model": "gemini-4-hydrogen-medium",
                        "input_tokens": 1200,
                        "cache_read_tokens": 0,
                        "output_tokens": 80,
                        "content": "Sub 2 done.",
                        "tool_calls": [],
                    },
                ],
            )

            # Add enough timed steps on Executor Sonnet vs Direct Sonnet in another conv to verify separate rooflines
            cid_direct = "44444444-ffff-0000-0000-000000000004"
            tr_dir: list[dict] = [
                {
                    "step_index": 0,
                    "type": "USER_INPUT",
                    "created_at": _iso(t0 + 100),
                    "content": "<USER_REQUEST>\nDirect Sonnet speed\n</USER_REQUEST>\n<USER_SETTINGS_CHANGE>\nThe user changed setting `Model Selection` from None to Claude Sonnet 4.6.\n</USER_SETTINGS_CHANGE>",
                }
            ]
            hk_dir: list[dict] = []
            cur = t0 + 101
            for j, out_tok in enumerate((100, 300, 600, 900), start=1):
                dur_s = 0.5 + out_tok / 200.0
                tr_dir.append(
                    {
                        "step_index": j,
                        "type": "PLANNER_RESPONSE",
                        "created_at": _iso(cur),
                        "model": "claude-sonnet-4-6",
                        "input_tokens": 1000,
                        "cache_read_tokens": 4000,
                        "output_tokens": out_tok,
                        "content": "Direct.",
                        "tool_calls": [],
                    }
                )
                hk_dir.append({"ts_ms": int(cur * 1000), "event": "PreInvocation", "conversation_id": cid_direct})
                hk_dir.append({"ts_ms": int((cur + dur_s) * 1000), "event": "PostInvocation", "conversation_id": cid_direct})
                cur += dur_s + 2
            write_jsonl(brain / cid_direct / ".system_generated" / "logs" / "transcript_full.jsonl", tr_dir)
            write_jsonl(state / "conversations" / f"{cid_direct}.hooks.jsonl", hk_dir)

            eng = MetricsEngine(brain_dir=brain, state_dir=state, as_of_date="2026-11-20")
            try:
                m = eng.get_metrics(cid)
                steps = m["steps"]
                self.assertEqual(
                    [s["model_name"] for s in steps],
                    [
                        "Planner · Gemini 4 Neon (High)",
                        "Planner · Gemini 4 Neon (High)",
                        "Executor · Claude Sonnet 4.6",
                        "Executor · Claude Sonnet 4.6",
                        "Planner · Gemini 4 Neon (High)",
                        "Claude Sonnet 4.6",
                    ],
                )
                self.assertEqual(
                    [s["counterfactual_model"] for s in steps],
                    [
                        "",
                        "",
                        "Gemini 4 Neon (High)",
                        "Gemini 4 Neon (High)",
                        "",
                        "",
                    ],
                )
                self.assertEqual(m["model_name"], "Claude Sonnet 4.6")

                sub_by_id = {it["conversation_id"]: it for it in m["subagents"]["items"]}
                self.assertEqual(sub_by_id[sub_inherit_id]["model_name"], "Subagent · Claude Sonnet 4.6")
                self.assertEqual(sub_by_id[sub_own_id]["model_name"], "Subagent · Gemini 4 Hydrogen (Medium)")

                by_m = {bm["model_name"]: bm for bm in m["by_model"]}
                self.assertIn("Planner · Gemini 4 Neon (High)", by_m)
                self.assertIn("Executor · Claude Sonnet 4.6", by_m)
                self.assertIn("Claude Sonnet 4.6", by_m)
                self.assertIn("Subagent · Claude Sonnet 4.6", by_m)
                self.assertIn("Subagent · Gemini 4 Hydrogen (Medium)", by_m)

                # Direct Sonnet roofline uses only Direct Sonnet steps (4 warm steps in cid_direct),
                # unpolluted by Executor · Claude Sonnet 4.6 (which has 1 warm step of its own)
                self.assertTrue(by_m["Claude Sonnet 4.6"]["latency_fit"]["available"])
                self.assertEqual(by_m["Claude Sonnet 4.6"]["latency_fit"]["warm_count"], 4)
                self.assertFalse(by_m["Executor · Claude Sonnet 4.6"]["latency_fit"]["available"])
                self.assertEqual(by_m["Executor · Claude Sonnet 4.6"]["latency_fit"]["warm_count"], 1)
            finally:
                eng.close()

    def test_system_message_subagent_and_user_quotes_do_not_spoof_orchestrator_or_model(self) -> None:
        """Quoted markers inside subagent `[Message]` payloads or `<USER_REQUEST>` must not flip phase/model, and multi-turn Planner segments backfill cleanly."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            brain = root / "brain"
            state = root / "state"
            cid = "55555555-aaaa-0000-0000-000000000005"

            t0 = datetime(2026, 12, 2, 7, 30, 0, tzinfo=timezone.utc).timestamp()

            def _iso(ep: float) -> str:
                return datetime.fromtimestamp(ep, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

            write_jsonl(
                brain / cid / ".system_generated" / "logs" / "transcript_full.jsonl",
                [
                    # Turn 0: Initial turn on Claude Sonnet 4.6 (before model switch)
                    {
                        "step_index": 0,
                        "type": "USER_INPUT",
                        "created_at": _iso(t0),
                        "content": (
                            "<USER_REQUEST>\nInitial Sonnet question\n</USER_REQUEST>\n"
                            "<USER_SETTINGS_CHANGE>\nThe user changed setting `Model Selection` from None to Claude Sonnet 4.6. No need to comment.\n</USER_SETTINGS_CHANGE>"
                        ),
                    },
                    {
                        "step_index": 1,
                        "type": "PLANNER_RESPONSE",
                        "created_at": _iso(t0 + 2),
                        "model": "claude-sonnet-4-6",
                        "input_tokens": 1000,
                        "cache_read_tokens": 0,
                        "output_tokens": 80,
                        "content": "Sonnet answer.",
                        "tool_calls": [],
                    },
                    # Turn 1: Switch to Neon High; user prose quotes a fake Model Selection change
                    {
                        "step_index": 2,
                        "type": "USER_INPUT",
                        "created_at": _iso(t0 + 10),
                        "content": (
                            "<USER_REQUEST>\nCheck changelog.\n"
                            "Example log: The user changed setting `Model Selection` from None to Fake Model.\n"
                            "</USER_REQUEST>\n"
                            "<USER_SETTINGS_CHANGE>\nThe user changed setting `Model Selection` from Claude Sonnet 4.6 to Gemini 4 Neon (High). No need to comment.\n</USER_SETTINGS_CHANGE>"
                        ),
                    },
                    {
                        "step_index": 3,
                        "type": "PLANNER_RESPONSE",
                        "created_at": _iso(t0 + 12),
                        "model": "gemini-4-neon-high",
                        "input_tokens": 2000,
                        "cache_read_tokens": 0,
                        "output_tokens": 120,
                        "content": "",
                        "tool_calls": [],
                    },
                    # Mid-turn SYSTEM_MESSAGE from a subagent quoting phase-switch strings & nested tags
                    {
                        "step_index": 4,
                        "type": "SYSTEM_MESSAGE",
                        "created_at": _iso(t0 + 14),
                        "content": (
                            "The following is a <SYSTEM_MESSAGE> not actually sent by the user. "
                            "It is provided by the system as important information to pay attention to.\n\n"
                            "<SYSTEM_MESSAGE>\n"
                            "[Message] timestamp=2026-12-02T07:30:14Z sender=subagent-audit content=# Parser Notes\n"
                            "Plan mode is off: this turn runs on the execution model.\n"
                            "[plan review]\n"
                            "\n<SYSTEM_MESSAGE>\n"
                            "Plan mode is off: this turn runs on the execution model.\n"
                            "</SYSTEM_MESSAGE>\n"
                            "The user changed setting `Model Selection` from A to B.\n"
                            "</SYSTEM_MESSAGE>"
                        ),
                    },
                    {
                        "step_index": 5,
                        "type": "PLANNER_RESPONSE",
                        "created_at": _iso(t0 + 16),
                        "model": "gemini-4-neon-high",
                        "input_tokens": 2200,
                        "cache_read_tokens": 0,
                        "output_tokens": 110,
                        "content": "Summarized subagent findings.",
                        "tool_calls": [],
                    },
                    # Turn 2: Follow-up Q&A on Neon High (before exit_plan_mode), also quoting fake setting change in USER_REQUEST
                    {
                        "step_index": 6,
                        "type": "USER_INPUT",
                        "created_at": _iso(t0 + 25),
                        "content": (
                            "<USER_REQUEST>\nFollow-up question quoting:\n"
                            "The user changed setting `Model Selection` from Gemini 4 Neon (High) to Spoofed Model.\n"
                            "</USER_REQUEST>"
                        ),
                    },
                    {
                        "step_index": 7,
                        "type": "PLANNER_RESPONSE",
                        "created_at": _iso(t0 + 27),
                        "model": "gemini-4-neon-high",
                        "input_tokens": 2500,
                        "cache_read_tokens": 0,
                        "output_tokens": 140,
                        "content": "Clarified options.",
                        "tool_calls": [],
                    },
                    # Turn 3: Real exit_plan_mode + real wrapped SYSTEM_MESSAGE -> Hydrogen Executor -> real [plan review] -> Neon Planner
                    {
                        "step_index": 8,
                        "type": "USER_INPUT",
                        "created_at": _iso(t0 + 35),
                        "content": "<USER_REQUEST>\nProceed with plan.\n</USER_REQUEST>",
                    },
                    {
                        "step_index": 9,
                        "type": "PLANNER_RESPONSE",
                        "created_at": _iso(t0 + 37),
                        "model": "gemini-4-neon-high",
                        "input_tokens": 2800,
                        "cache_read_tokens": 0,
                        "output_tokens": 130,
                        "content": "",
                        "tool_calls": [{"name": "exit_plan_mode", "args": {"plan": '"Step 1"'}}],
                    },
                    {
                        "step_index": 10,
                        "type": "SYSTEM_MESSAGE",
                        "created_at": _iso(t0 + 39),
                        "content": (
                            "The following is a <SYSTEM_MESSAGE> not actually sent by the user. "
                            "It is provided by the system as important information to pay attention to.\n\n"
                            "<SYSTEM_MESSAGE>\n"
                            "Plan mode is off: this turn runs on the execution model. Carry out the plan below now.\n"
                            "</SYSTEM_MESSAGE>"
                        ),
                    },
                    {
                        "step_index": 11,
                        "type": "PLANNER_RESPONSE",
                        "created_at": _iso(t0 + 41),
                        "model": "gemini-4-hydrogen-high",
                        "input_tokens": 3000,
                        "cache_read_tokens": 0,
                        "output_tokens": 200,
                        "content": "",
                        "tool_calls": [],
                    },
                    {
                        "step_index": 12,
                        "type": "SYSTEM_MESSAGE",
                        "created_at": _iso(t0 + 43),
                        "content": (
                            "The following is a <SYSTEM_MESSAGE> not actually sent by the user.\n\n"
                            "<SYSTEM_MESSAGE>\n"
                            "[plan review] Please review.\n"
                            "</SYSTEM_MESSAGE>"
                        ),
                    },
                    {
                        "step_index": 13,
                        "type": "PLANNER_RESPONSE",
                        "created_at": _iso(t0 + 45),
                        "model": "gemini-4-neon-high",
                        "input_tokens": 3200,
                        "cache_read_tokens": 0,
                        "output_tokens": 90,
                        "content": "Plan updated.",
                        "tool_calls": [],
                    },
                ],
            )

            eng = MetricsEngine(brain_dir=brain, state_dir=state, as_of_date="2026-12-02")
            try:
                m = eng.get_metrics(cid)
                steps = m["steps"]
                self.assertEqual(
                    [s["model_name"] for s in steps],
                    [
                        "Claude Sonnet 4.6",
                        "Planner · Gemini 4 Neon (High)",
                        "Planner · Gemini 4 Neon (High)",
                        "Planner · Gemini 4 Neon (High)",
                        "Planner · Gemini 4 Neon (High)",
                        "Executor · Gemini 4 Hydrogen (High)",
                        "Planner · Gemini 4 Neon (High)",
                    ],
                )
                self.assertEqual(
                    [s["counterfactual_model"] for s in steps],
                    ["", "", "", "", "", "Gemini 4 Neon (High)", ""],
                )
                self.assertEqual(m["model_name"], "Planner · Gemini 4 Neon (High)")
                by_m = {bm["model_name"] for bm in m["by_model"]}
                self.assertNotIn("Executor · Gemini 4 Neon (High)", by_m)
                self.assertNotIn("Gemini 4 Neon (High)", by_m)
            finally:
                eng.close()

    def test_opaque_routing_slugs_legacy_vs_new_raw_model_and_calibrated_fallback(self) -> None:
        """Legacy Orchestrator (<Base>) preserves Carbon; new opaque slugs stay unpriced; raw_model is preserved."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            brain = root / "brain"
            state = root / "state"
            cid_legacy = "66666666-1111-1111-1111-111111111111"
            cid_new = "77777777-2222-2222-2222-222222222222"
            cid_btw = "88888888-3333-3333-3333-333333333333"
            cid_tiered = "99999999-4444-4444-4444-444444444444"

            # 1. Legacy Orchestrator (Carbon) with opaque step slugs keeps Orchestrator (Carbon) · Planner / Executor
            write_jsonl(
                brain / cid_legacy / ".system_generated" / "logs" / "transcript_full.jsonl",
                [
                    {
                        "step_index": 0,
                        "type": "USER_INPUT",
                        "created_at": "2026-11-16T10:00:00Z",
                        "content": "<USER_REQUEST>\nLegacy orch\n</USER_REQUEST>\n<USER_SETTINGS_CHANGE>\nThe user changed setting `Model Selection` from None to Orchestrator (Carbon).\n</USER_SETTINGS_CHANGE>",
                    },
                    {
                        "step_index": 1,
                        "type": "PLANNER_RESPONSE",
                        "created_at": "2026-11-16T10:00:01Z",
                        "model": "gemini-pro-orchestrator",
                        "input_tokens": 1000,
                        "cache_read_tokens": 0,
                        "output_tokens": 100,
                        "content": "",
                        "tool_calls": [{"name": "exit_plan_mode", "args": {"plan": '"Go"'}}],
                    },
                    {
                        "step_index": 2,
                        "type": "SYSTEM_MESSAGE",
                        "created_at": "2026-11-16T10:00:05Z",
                        "content": "<SYSTEM_MESSAGE>\nPlan mode is off: this turn runs on the execution model.\n</SYSTEM_MESSAGE>",
                    },
                    {
                        "step_index": 3,
                        "type": "PLANNER_RESPONSE",
                        "created_at": "2026-11-16T10:00:06Z",
                        "model": "gemini-flash-worker-agy",
                        "input_tokens": 1200,
                        "cache_read_tokens": 0,
                        "output_tokens": 150,
                        "content": "Done.",
                        "tool_calls": [],
                    },
                ],
            )

            # 2. New conversation without explicit Orchestrator (<Base>) keeps opaque slugs unpriced
            write_jsonl(
                brain / cid_new / ".system_generated" / "logs" / "transcript_full.jsonl",
                [
                    {
                        "step_index": 0,
                        "type": "USER_INPUT",
                        "created_at": "2026-12-10T10:00:00Z",
                        "content": "<USER_REQUEST>\nDefault entry point\n</USER_REQUEST>",
                    },
                    {
                        "step_index": 1,
                        "type": "PLANNER_RESPONSE",
                        "created_at": "2026-12-10T10:00:01Z",
                        "model": "gemini-pro-orchestrator",
                        "input_tokens": 1000,
                        "cache_read_tokens": 0,
                        "output_tokens": 100,
                        "content": "Planned.",
                        "tool_calls": [],
                    },
                    {
                        "step_index": 2,
                        "type": "PLANNER_RESPONSE",
                        "created_at": "2026-12-10T10:00:05Z",
                        "model": "gemini-flash-worker-agy",
                        "input_tokens": 1200,
                        "cache_read_tokens": 0,
                        "output_tokens": 150,
                        "content": "Executed.",
                        "tool_calls": [],
                    },
                ],
            )

            # 3. /btw thread with gemini-pro-orchestrator-neon resolves to Subagent · Gemini 4 Neon
            write_jsonl(
                brain / cid_new / ".system_generated" / "logs" / "transcript_full.jsonl",
                [
                    {
                        "step_index": 0,
                        "type": "USER_INPUT",
                        "created_at": "2026-12-10T10:00:00Z",
                        "content": "<USER_REQUEST>\nDefault entry point\n</USER_REQUEST>",
                    },
                    {
                        "step_index": 1,
                        "type": "PLANNER_RESPONSE",
                        "created_at": "2026-12-10T10:00:01Z",
                        "model": "gemini-pro-orchestrator",
                        "input_tokens": 1000,
                        "cache_read_tokens": 0,
                        "output_tokens": 100,
                        "content": "Planned.",
                        "tool_calls": [],
                    },
                    {
                        "step_index": 2,
                        "type": "PLANNER_RESPONSE",
                        "created_at": "2026-12-10T10:00:05Z",
                        "model": "gemini-flash-worker-agy",
                        "input_tokens": 1200,
                        "cache_read_tokens": 0,
                        "output_tokens": 150,
                        "content": "Executed.",
                        "tool_calls": [],
                    },
                ],
            )
            cid_parent_neon = "aaaaaaaa-9999-9999-9999-999999999999"
            write_jsonl(
                brain / cid_parent_neon / ".system_generated" / "logs" / "transcript_full.jsonl",
                [
                    {
                        "step_index": 0,
                        "type": "USER_INPUT",
                        "created_at": "2026-12-10T11:00:00Z",
                        "content": "<USER_REQUEST>\nParent\n</USER_REQUEST>",
                    },
                    {
                        "step_index": 1,
                        "type": "PLANNER_RESPONSE",
                        "created_at": "2026-12-10T11:00:01Z",
                        "model": "gemini-4-neon-high",
                        "input_tokens": 1000,
                        "cache_read_tokens": 0,
                        "output_tokens": 100,
                        "content": "",
                        "tool_calls": [{"name": "invoke_subagent", "args": {"Role": '"Btw"'}}],
                    },
                    {
                        "step_index": 2,
                        "type": "GENERIC",
                        "created_at": "2026-12-10T11:00:02Z",
                        "content": f"Created At: 2026-12-10T11:00:02Z\nCompleted At: 2026-12-10T11:00:03Z\nSpawned {cid_btw}",
                    },
                ],
            )
            write_jsonl(
                brain / cid_btw / ".system_generated" / "logs" / "transcript_full.jsonl",
                [
                    {
                        "step_index": 0,
                        "type": "USER_INPUT",
                        "created_at": "2026-12-10T11:00:02Z",
                        "content": "Side question",
                    },
                    {
                        "step_index": 1,
                        "type": "PLANNER_RESPONSE",
                        "created_at": "2026-12-10T11:00:02Z",
                        "model": "gemini-pro-orchestrator-neon",
                        "input_tokens": 500,
                        "cache_read_tokens": 0,
                        "output_tokens": 80,
                        "content": "Answer.",
                        "tool_calls": [],
                    },
                ],
            )

            # 4. Tiered vs untiered Hydrogen preserve distinct raw_model under unified display model + calibrated fallback
            write_jsonl(
                brain / cid_tiered / ".system_generated" / "logs" / "transcript_full.jsonl",
                [
                    {
                        "step_index": 0,
                        "type": "USER_INPUT",
                        "created_at": "2026-12-10T12:00:00Z",
                        "content": "Test variants & calibrated thinking",
                    },
                    {
                        "step_index": 1,
                        "type": "PLANNER_RESPONSE",
                        "created_at": "2026-12-10T12:00:01Z",
                        "model": "gemini-4-hydrogen-tiered-high",
                        "input_tokens": 1000,
                        "cache_read_tokens": 0,
                        "output_tokens": 500,
                        "thinking": "Thoughts",
                        "content": "c" * 290,  # 290 / 2.9 = 100 visible tokens
                        "tool_calls": [{"name": "read_file", "args": {"Path": '"a"'}}],  # ~44 chars / 2.2 = 20
                    },
                    {
                        "step_index": 2,
                        "type": "PLANNER_RESPONSE",
                        "created_at": "2026-12-10T12:00:02Z",
                        "model": "gemini-4-hydrogen-high",
                        "input_tokens": 1600,
                        "cache_read_tokens": 0,
                        "output_tokens": 300,
                        "thinking": "More thoughts",
                        "content": "c" * 290,  # 290 / 2.9 = 100 visible -> 200 thinking
                        "tool_calls": [],
                    },
                ],
            )

            eng = MetricsEngine(brain_dir=brain, state_dir=state, as_of_date="2026-12-10")
            try:
                m_leg = eng.get_metrics(cid_legacy)
                self.assertEqual(
                    [s["model_name"] for s in m_leg["steps"]],
                    ["Orchestrator (Carbon) · Planner", "Orchestrator (Carbon) · Executor"],
                )
                self.assertEqual(
                    [s["raw_model"] for s in m_leg["steps"]],
                    ["gemini-pro-orchestrator", "gemini-flash-worker-agy"],
                )
                self.assertEqual(m_leg["steps"][0]["pricing_status"], "priced")
                self.assertEqual(m_leg["steps"][1]["pricing_status"], "priced")

                m_new = eng.get_metrics(cid_new)
                self.assertEqual(
                    [s["model_name"] for s in m_new["steps"]],
                    ["Gemini Pro Orchestrator", "Gemini Flash Worker"],
                )
                self.assertEqual(
                    [s["pricing_status"] for s in m_new["steps"]],
                    ["unpriced", "unpriced"],
                )

                m_btw = eng.get_metrics(cid_btw)
                self.assertEqual(m_btw["steps"][0]["model_name"], "Subagent · Gemini 4 Neon")
                self.assertEqual(m_btw["steps"][0]["raw_model"], "gemini-pro-orchestrator-neon")
                self.assertEqual(m_btw["steps"][0]["pricing_status"], "priced")

                m_tier = eng.get_metrics(cid_tiered)
                self.assertEqual(
                    [s["model_name"] for s in m_tier["steps"]],
                    ["Gemini 4 Hydrogen (High)", "Gemini 4 Hydrogen (High)"],
                )
                self.assertEqual(
                    [s["raw_model"] for s in m_tier["steps"]],
                    ["gemini-4-hydrogen-tiered-high", "gemini-4-hydrogen-high"],
                )
                self.assertEqual(len(m_tier["by_model"]), 1)
                self.assertEqual(m_tier["steps"][1]["est_visible_tokens"], 100)
                self.assertEqual(m_tier["steps"][1]["est_thinking_tokens"], 200)
                self.assertFalse(m_tier["steps"][1]["thinking_exact"])
            finally:
                eng.close()


if __name__ == "__main__":
    unittest.main()
