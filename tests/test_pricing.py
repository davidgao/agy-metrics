"""Tests for bundled pricing resolution, overrides, Orchestrator savings, and pools."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

TESTS_DIR = Path(__file__).resolve().parent
if str(TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(TESTS_DIR))

from helpers import REPO_ROOT, write_jsonl  # noqa: E402
from agy_metrics.engine import ALL_CONVERSATIONS_ID, MetricsEngine  # noqa: E402
from agy_metrics.pricing import PricingCatalog  # noqa: E402


class TestPricing(unittest.TestCase):
    def test_pricing_catalog_resolution_and_date_promotion(self) -> None:
        raw_bundled = json.loads(
            (REPO_ROOT / "agy_metrics" / "pricing.json").read_text(encoding="utf-8")
        )
        self.assertNotIn("quota_plans", raw_bundled)

        with tempfile.TemporaryDirectory() as tmp:
            state = Path(tmp) / "state"
            cat_pre = PricingCatalog(state_dir=state, as_of_date="2026-11-15")
            self.assertEqual(cat_pre.credits_per_usd, 100.0)
            self.assertFalse(cat_pre.override_active)

            cases = [
                ("Gemini 4 Carbon (High)", "gemini-4-carbon", 4.0, 0.2, 20.0),
                ("Gemini 4 Argon", "gemini-4-argon", 4.0, 0.2, 20.0),
                ("Gemini 4 Neon (High)", "gemini-4-neon", 3.0, 0.15, 15.0),
                ("gemini-4-neon", "gemini-4-neon", 3.0, 0.15, 15.0),
                ("Subagent · Gemini 4 Neon (High)", "gemini-4-neon", 3.0, 0.15, 15.0),
                ("Gemini Helium (High)", "gemini-helium", 1.5, 0.075, 7.5),
                ("gemini-helium", "gemini-helium", 1.5, 0.075, 7.5),
                ("gemini-helium-xhigh", "gemini-helium", 1.5, 0.075, 7.5),
                ("gemini-helium-minimal", "gemini-helium", 1.5, 0.075, 7.5),
                ("gemini-4-helium-high", "gemini-helium", 1.5, 0.075, 7.5),
                ("Subagent · Gemini Helium (High)", "gemini-helium", 1.5, 0.075, 7.5),
                ("gemini-4-hydrogen", "gemini-4-hydrogen", 1.5, 0.075, 7.5),
                ("Subagent · Gemini 4 Hydrogen (High)", "gemini-4-hydrogen", 1.5, 0.075, 7.5),
                ("Gemini 3 Flash-Lite", "gemini-flash-lite", 0.3, 0.03, 2.5),
                ("Subagent · flash_lite", "gemini-flash-lite", 0.3, 0.03, 2.5),
                ("Subagent · Gemini Flash-Lite", "gemini-flash-lite", 0.3, 0.03, 2.5),
                ("Gemini 3 Flash", "gemini-flash", 0.75, 0.075, 3.75),
                ("Gemini 3.8 Flash", "gemini-flash", 0.75, 0.075, 3.75),
                ("Gemini 3.1 Pro (High)", "gemini-pro", 2.0, 0.2, 12.0),
                ("Gemini 3.1 Pro Preview", "gemini-pro", 2.0, 0.2, 12.0),
                ("Subagent · pro", "gemini-pro", 2.0, 0.2, 12.0),
                ("Subagent · Gemini Pro", "gemini-pro", 2.0, 0.2, 12.0),
                ("Claude Opus 4.6 (Thinking)", "claude-opus", 4.0, 0.2, 20.0),
                ("Claude Opus 5.5 (High)", "claude-opus", 4.0, 0.2, 20.0),
                ("Claude Sonnet 4.6", "claude-sonnet", 2.0, 0.1, 10.0),
                ("Claude Sonnet 5.5 (Medium)", "claude-sonnet", 2.0, 0.1, 10.0),
                ("Claude Haiku 4.5", "claude-haiku", 0.8, 0.08, 4.0),
                ("GPT-OSS 120B (Medium)", "gpt-oss", 0.15, 0.015, 0.6),
            ]
            for raw_name, exp_id, exp_in, exp_cr, exp_out in cases:
                res = cat_pre.resolve_model(raw_name)
                self.assertEqual(res.status, "priced", raw_name)
                assert res.entry is not None
                self.assertEqual(res.entry.catalog_id, exp_id, raw_name)
                self.assertEqual(
                    res.entry.pool,
                    "partner" if exp_id.startswith(("claude-", "gpt-")) else "gemini",
                    raw_name,
                )
                self.assertAlmostEqual(res.entry.rates["input"], exp_in, places=6, msg=raw_name)
                self.assertAlmostEqual(res.entry.rates["cache_read"], exp_cr, places=6, msg=raw_name)
                self.assertAlmostEqual(res.entry.rates["output"], exp_out, places=6, msg=raw_name)

            exec_carbon = cat_pre.resolve_model("Orchestrator (Carbon) · Executor")
            self.assertEqual(exec_carbon.status, "priced")
            self.assertEqual(exec_carbon.orchestrator_role, "executor")
            assert exec_carbon.entry is not None and exec_carbon.counterfactual_planner is not None
            self.assertEqual(exec_carbon.entry.catalog_id, "gemini-4-hydrogen")
            self.assertEqual(exec_carbon.counterfactual_planner.catalog_id, "gemini-4-carbon")

            exec_argon = cat_pre.resolve_model("Orchestrator (Argon) · Executor")
            self.assertEqual(exec_argon.orchestrator_role, "executor")
            assert exec_argon.counterfactual_planner is not None
            self.assertEqual(exec_argon.counterfactual_planner.catalog_id, "gemini-4-argon")

            exec_neon = cat_pre.resolve_model("Orchestrator (Neon) · Executor")
            self.assertEqual(exec_neon.status, "priced")
            self.assertEqual(exec_neon.orchestrator_role, "executor")
            assert exec_neon.entry is not None and exec_neon.counterfactual_planner is not None
            self.assertEqual(exec_neon.entry.catalog_id, "gemini-4-hydrogen")
            self.assertEqual(exec_neon.counterfactual_planner.catalog_id, "gemini-4-neon")

            plan_neon = cat_pre.resolve_model("Orchestrator (Neon) · Planner")
            self.assertEqual(plan_neon.orchestrator_role, "planner")
            assert plan_neon.entry is not None
            self.assertEqual(plan_neon.entry.catalog_id, "gemini-4-neon")
            self.assertFalse(plan_neon.entry.has_future_change)

            exec_helium = cat_pre.resolve_model("Orchestrator (Helium) · Executor")
            self.assertEqual(exec_helium.status, "priced")
            self.assertEqual(exec_helium.orchestrator_role, "executor")
            assert exec_helium.entry is not None and exec_helium.counterfactual_planner is not None
            self.assertEqual(exec_helium.entry.catalog_id, "gemini-4-hydrogen")
            self.assertEqual(exec_helium.counterfactual_planner.catalog_id, "gemini-helium")

            plan_helium = cat_pre.resolve_model("Orchestrator (Helium) · Planner")
            self.assertEqual(plan_helium.orchestrator_role, "planner")
            assert plan_helium.entry is not None
            self.assertEqual(plan_helium.entry.catalog_id, "gemini-helium")
            self.assertFalse(plan_helium.entry.has_future_change)
            self.assertFalse(plan_helium.entry.deprecated)

            plan_carbon = cat_pre.resolve_model("Orchestrator (Carbon) · Planner")
            self.assertEqual(plan_carbon.orchestrator_role, "planner")
            assert plan_carbon.entry is not None
            self.assertEqual(plan_carbon.entry.catalog_id, "gemini-4-carbon")

            for unattr in ("unknown", "auto", ""):
                res_u = cat_pre.resolve_model(unattr)
                self.assertEqual(res_u.status, "unattributed")
                self.assertIsNone(res_u.entry)

            self.assertEqual(cat_pre.resolve_model("some-future-custom-model-9000").status, "unpriced")

            carbon_pre = cat_pre.resolve_model("Gemini 4 Carbon").entry
            argon_pre = cat_pre.resolve_model("Gemini 4 Argon").entry
            neon_pre = cat_pre.resolve_model("Gemini 4 Neon").entry
            flash_pre = cat_pre.resolve_model("Gemini 3 Flash").entry
            assert carbon_pre is not None and argon_pre is not None and neon_pre is not None and flash_pre is not None
            self.assertFalse(carbon_pre.has_future_change)
            self.assertFalse(carbon_pre.deprecated)
            self.assertEqual(carbon_pre.deprecated_note, "")
            self.assertTrue(argon_pre.deprecated)
            self.assertIn("historical", argon_pre.deprecated_note.lower())
            self.assertFalse(neon_pre.deprecated)
            self.assertTrue(flash_pre.has_future_change)
            self.assertEqual(flash_pre.future_effective_date, "2027-01-01")

            argon_val = cat_pre.value_model_group("Gemini 4 Argon", 1, 1000, 0, 100)
            self.assertTrue(argon_val["deprecated"])
            self.assertIn("historical", argon_val["deprecated_note"].lower())
            cfg_items = {item["id"]: item for item in cat_pre.get_config()["catalog"]}
            self.assertTrue(cfg_items["gemini-4-argon"]["deprecated"])
            self.assertFalse(cfg_items["gemini-4-carbon"]["deprecated"])
            self.assertFalse(cfg_items["gemini-helium"]["deprecated"])

            cat_dec = PricingCatalog(state_dir=state, as_of_date="2026-12-01")
            carbon_dec = cat_dec.resolve_model("Orchestrator (Carbon) · Planner").entry
            argon_dec = cat_dec.resolve_model("Orchestrator (Argon) · Planner").entry
            flash_dec = cat_dec.resolve_model("Gemini 3 Flash").entry
            assert carbon_dec is not None and argon_dec is not None and flash_dec is not None
            self.assertAlmostEqual(carbon_dec.rates["input"], 4.0, places=6)
            self.assertFalse(carbon_dec.has_future_change)
            self.assertAlmostEqual(argon_dec.rates["input"], 4.0, places=6)
            self.assertFalse(argon_dec.has_future_change)
            self.assertAlmostEqual(flash_dec.rates["input"], 0.75, places=6)
            self.assertTrue(flash_dec.has_future_change)

            cat_jan = PricingCatalog(state_dir=state, as_of_date="2027-01-01")
            flash_jan = cat_jan.resolve_model("Gemini 3 Flash").entry
            assert flash_jan is not None
            self.assertAlmostEqual(flash_jan.rates["input"], 1.5, places=6)
            self.assertFalse(flash_jan.has_future_change)

    def test_valuation_orchestrator_savings_subagents_and_all_mode(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            brain = root / "brain"
            state = root / "state"
            cid_orch = "aaaaaaaa-1111-1111-1111-111111111111"
            cid_sub = "bbbbbbbb-2222-2222-2222-222222222222"
            cid_flash = "cccccccc-3333-3333-3333-333333333333"

            write_jsonl(
                brain / cid_orch / ".system_generated" / "logs" / "transcript_full.jsonl",
                [
                    {
                        "step_index": 0,
                        "type": "USER_INPUT",
                        "created_at": "2026-11-15T10:00:00Z",
                        "content": "<USER_REQUEST>\nOrchestrated run\n</USER_REQUEST>\n<USER_SETTINGS_CHANGE>\nThe user changed setting `Model Selection` from None to Orchestrator (Carbon). No need to comment.\n</USER_SETTINGS_CHANGE>",
                    },
                    {
                        "step_index": 1,
                        "type": "PLANNER_RESPONSE",
                        "created_at": "2026-11-15T10:00:01Z",
                        "input_tokens": 1_000_000,
                        "cache_read_tokens": 2_000_000,
                        "output_tokens": 100_000,
                        "thinking": "Plan.",
                        "content": "",
                        "tool_calls": [{"name": "exit_plan_mode", "args": {"plan": '"Go"'}}],
                    },
                    {
                        "step_index": 2,
                        "type": "SYSTEM_MESSAGE",
                        "created_at": "2026-11-15T10:00:05Z",
                        "content": "<SYSTEM_MESSAGE>\nPlan mode is off: this turn runs on the execution model.\n</SYSTEM_MESSAGE>",
                    },
                    {
                        "step_index": 3,
                        "type": "PLANNER_RESPONSE",
                        "created_at": "2026-11-15T10:00:06Z",
                        "input_tokens": 1_000_000,
                        "cache_read_tokens": 2_000_000,
                        "output_tokens": 100_000,
                        "thinking": "",
                        "content": "",
                        "tool_calls": [
                            {"name": "invoke_subagent", "args": {"Role": '"Fast Helper"', "Model": '"flash_lite"'}}
                        ],
                    },
                    {
                        "step_index": 4,
                        "type": "GENERIC",
                        "created_at": "2026-11-15T10:00:08Z",
                        "content": f"Created At: 2026-11-15T10:00:08Z\nCompleted At: 2026-11-15T10:00:10Z\nSpawned {cid_sub}\n",
                    },
                ],
            )
            write_jsonl(
                brain / cid_sub / ".system_generated" / "logs" / "transcript_full.jsonl",
                [
                    {"step_index": 0, "type": "USER_INPUT", "created_at": "2026-11-15T10:00:07Z", "content": "<USER_REQUEST>\nDo subagent task\n</USER_REQUEST>"},
                    {
                        "step_index": 1,
                        "type": "PLANNER_RESPONSE",
                        "created_at": "2026-11-15T10:00:08Z",
                        "input_tokens": 1_000_000,
                        "cache_read_tokens": 0,
                        "output_tokens": 100_000,
                        "thinking": "",
                        "content": "Subagent finished.",
                        "tool_calls": [],
                    },
                ],
            )
            write_jsonl(
                brain / cid_flash / ".system_generated" / "logs" / "transcript_full.jsonl",
                [
                    {
                        "step_index": 0,
                        "type": "USER_INPUT",
                        "created_at": "2026-11-15T11:00:00Z",
                        "content": "<USER_REQUEST>\nFlash conversation\n</USER_REQUEST>\n<USER_SETTINGS_CHANGE>\nThe user changed setting `Model Selection` from None to Gemini 3 Flash. No need to comment.\n</USER_SETTINGS_CHANGE>",
                    },
                    {
                        "step_index": 1,
                        "type": "PLANNER_RESPONSE",
                        "created_at": "2026-11-15T11:00:02Z",
                        "input_tokens": 1_000_000,
                        "cache_read_tokens": 0,
                        "output_tokens": 200_000,
                        "thinking": "",
                        "content": "Flash reply.",
                        "tool_calls": [],
                    },
                ],
            )

            engine = MetricsEngine(brain_dir=brain, state_dir=state, as_of_date="2026-11-15")
            try:
                m_orch = engine.get_metrics(cid_orch)
                val = m_orch["valuation"]
                self.assertAlmostEqual(val["own"]["cost_usd"], 8.80, places=6)
                self.assertAlmostEqual(val["own"]["credits"], 880.0, places=6)
                self.assertAlmostEqual(val["own"]["future_cost_usd"], 8.80, places=6)
                self.assertAlmostEqual(val["subagents"]["cost_usd"], 0.55, places=6)
                self.assertAlmostEqual(val["cost_usd"], 9.35, places=6)
                self.assertAlmostEqual(val["future_cost_usd"], 9.35, places=6)
                self.assertFalse(val["has_future_change"])
                self.assertEqual(val["future_effective_dates"], [])

                orch_sav = val["orchestrator"]
                self.assertTrue(orch_sav["present"])
                self.assertAlmostEqual(orch_sav["savings_usd"], 4.00, places=6)
                self.assertAlmostEqual(orch_sav["savings_pct"], 31.2, places=4)
                self.assertAlmostEqual(orch_sav["future_savings_usd"], 4.00, places=6)
                self.assertAlmostEqual(orch_sav["future_savings_pct"], 31.2, places=4)

                self.assertAlmostEqual(m_orch["steps"][0]["cost_usd"], 6.40, places=6)
                self.assertAlmostEqual(m_orch["steps"][1]["cost_usd"], 2.40, places=6)
                self.assertAlmostEqual(m_orch["subagents"]["items"][0]["cost_usd"], 0.55, places=6)

                m_flash = engine.get_metrics(cid_flash)
                self.assertAlmostEqual(m_flash["valuation"]["cost_usd"], 1.50, places=6)
                self.assertAlmostEqual(m_flash["valuation"]["future_cost_usd"], 3.00, places=6)
                self.assertFalse(m_flash["valuation"]["orchestrator"]["present"])

                engine2 = MetricsEngine(brain_dir=brain, state_dir=state, as_of_date="2026-11-15")
                try:
                    m_all = engine2.get_metrics(ALL_CONVERSATIONS_ID, window="all")
                    self.assertEqual(engine2._transcript_open_count, 0)
                    self.assertEqual(sum(1 for c in engine2._conversations.values() if c.hydrated), 0)
                finally:
                    engine2.close()
                v_all = m_all["valuation"]
                self.assertAlmostEqual(v_all["cost_usd"], 10.85, places=6)
                self.assertAlmostEqual(v_all["future_cost_usd"], 12.35, places=6)
                self.assertEqual(v_all["future_effective_dates"], ["2027-01-01"])

                dumped = json.dumps(m_all).lower()
                self.assertNotIn("cache_savings", dumped)
                self.assertNotIn("kv_savings", dumped)
            finally:
                engine.close()

    def test_multi_window_5h_7d_pool_and_model_scoped_valuation(self) -> None:
        fixed_now = datetime(2026, 11, 15, 18, 25, 0, tzinfo=timezone.utc).timestamp()

        def _iso(ep: float) -> str:
            return datetime.fromtimestamp(ep, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            brain = root / "brain"
            state = root / "state"
            cid_span = "eeeeeeee-5555-5555-5555-555555555555"
            cid_sub = "ffffffff-6666-6666-6666-666666666666"
            cid_fresh = "11111111-7777-7777-7777-777777777777"
            cid_arch = "22222222-8888-8888-8888-888888888888"

            t_10d = fixed_now - 10 * 86400
            t_2d = fixed_now - 2 * 86400
            t_2h = fixed_now - 2 * 3600
            t_1h = fixed_now - 3600
            t_4h55m = fixed_now - (4 * 3600 + 55 * 60)
            t_14d = fixed_now - 14 * 86400

            write_jsonl(
                brain / cid_span / ".system_generated" / "logs" / "transcript_full.jsonl",
                [
                    {
                        "step_index": 0,
                        "type": "USER_INPUT",
                        "created_at": _iso(t_10d - 1.0),
                        "content": "<USER_REQUEST>\nStart on Sonnet\n</USER_REQUEST>\n<USER_SETTINGS_CHANGE>\nThe user changed setting `Model Selection` from None to Claude Sonnet 4.6. No need to comment.\n</USER_SETTINGS_CHANGE>",
                    },
                    {
                        "step_index": 1,
                        "type": "PLANNER_RESPONSE",
                        "created_at": _iso(t_10d),
                        "input_tokens": 1_000_000,
                        "cache_read_tokens": 2_000_000,
                        "output_tokens": 100_000,
                        "content": "Partner step done.",
                        "tool_calls": [],
                    },
                    {
                        "step_index": 2,
                        "type": "USER_INPUT",
                        "created_at": _iso(t_2d - 1.0),
                        "content": "<USER_REQUEST>\nContinue with Orchestrator\n</USER_REQUEST>\n<USER_SETTINGS_CHANGE>\nThe user changed setting `Model Selection` from Claude Sonnet 4.6 to Orchestrator (Carbon). No need to comment.\n</USER_SETTINGS_CHANGE>",
                    },
                    {
                        "step_index": 3,
                        "type": "PLANNER_RESPONSE",
                        "created_at": _iso(t_2d),
                        "input_tokens": 1_000_000,
                        "cache_read_tokens": 2_000_000,
                        "output_tokens": 100_000,
                        "thinking": "Planning.",
                        "content": "",
                        "tool_calls": [{"name": "exit_plan_mode", "args": {"plan": '"Go"'}}],
                    },
                    {
                        "step_index": 4,
                        "type": "SYSTEM_MESSAGE",
                        "created_at": _iso(t_2h - 1.0),
                        "content": "<SYSTEM_MESSAGE>\nPlan mode is off: this turn runs on the execution model.\n</SYSTEM_MESSAGE>",
                    },
                    {
                        "step_index": 5,
                        "type": "PLANNER_RESPONSE",
                        "created_at": _iso(t_2h),
                        "input_tokens": 1_000_000,
                        "cache_read_tokens": 2_000_000,
                        "output_tokens": 100_000,
                        "content": "",
                        "tool_calls": [{"name": "invoke_subagent", "args": {"Role": '"Helper"', "Model": '"flash_lite"'}}],
                    },
                    {
                        "step_index": 6,
                        "type": "GENERIC",
                        "created_at": _iso(t_2h + 1.0),
                        "content": f"Created At: {_iso(t_2h + 1.0)}\nCompleted At: {_iso(t_2h + 2.0)}\nSpawned {cid_sub}\n",
                    },
                ],
            )
            write_jsonl(
                brain / cid_sub / ".system_generated" / "logs" / "transcript_full.jsonl",
                [
                    {"step_index": 0, "type": "USER_INPUT", "created_at": _iso(t_1h - 1.0), "content": "<USER_REQUEST>\nRun subagent\n</USER_REQUEST>"},
                    {
                        "step_index": 1,
                        "type": "PLANNER_RESPONSE",
                        "created_at": _iso(t_1h),
                        "input_tokens": 1_000_000,
                        "cache_read_tokens": 0,
                        "output_tokens": 100_000,
                        "content": "Subagent finished.",
                        "tool_calls": [],
                    },
                ],
            )
            write_jsonl(
                brain / cid_fresh / ".system_generated" / "logs" / "transcript_full.jsonl",
                [
                    {
                        "step_index": 0,
                        "type": "USER_INPUT",
                        "created_at": _iso(t_4h55m - 1.0),
                        "content": "<USER_REQUEST>\nFresh Haiku run\n</USER_REQUEST>\n<USER_SETTINGS_CHANGE>\nThe user changed setting `Model Selection` from None to Claude Haiku 4.5. No need to comment.\n</USER_SETTINGS_CHANGE>",
                    },
                    {
                        "step_index": 1,
                        "type": "PLANNER_RESPONSE",
                        "created_at": _iso(t_4h55m),
                        "input_tokens": 1_000_000,
                        "cache_read_tokens": 1_000_000,
                        "output_tokens": 100_000,
                        "content": "Haiku reply.",
                        "tool_calls": [],
                    },
                ],
            )
            write_jsonl(
                brain / cid_arch / ".system_generated" / "logs" / "transcript_full.jsonl",
                [
                    {
                        "step_index": 0,
                        "type": "USER_INPUT",
                        "created_at": _iso(t_14d - 1.0),
                        "content": "<USER_REQUEST>\nArchived Flash run\n</USER_REQUEST>\n<USER_SETTINGS_CHANGE>\nThe user changed setting `Model Selection` from None to Gemini 3 Flash. No need to comment.\n</USER_SETTINGS_CHANGE>",
                    },
                    {
                        "step_index": 1,
                        "type": "PLANNER_RESPONSE",
                        "created_at": _iso(t_14d),
                        "input_tokens": 1_000_000,
                        "cache_read_tokens": 0,
                        "output_tokens": 200_000,
                        "content": "Old flash reply.",
                        "tool_calls": [],
                    },
                ],
            )

            with patch("agy_metrics.engine.time.time", return_value=fixed_now):
                engine = MetricsEngine(brain_dir=brain, state_dir=state, as_of_date="2026-11-15")
                try:
                    m_span = engine.get_metrics(cid_span)
                    json.dumps(m_span)
                    v_span = m_span["valuation"]
                    self.assertGreaterEqual(v_span["conversation_age_s"], 7 * 86400)
                    w_span = v_span["windows"]

                    w5 = w_span["5h"]
                    self.assertEqual(w5["total_steps"], 2)
                    self.assertAlmostEqual(w5["cost_usd"], 2.95, places=6)
                    self.assertAlmostEqual(w5["by_pool"]["gemini"]["orchestrator"]["savings_usd"], 4.00, places=6)
                    self.assertNotIn("Orchestrator (Carbon) · Planner", w5["by_model"])

                    w7 = w_span["7d"]
                    self.assertEqual(w7["total_steps"], 3)
                    self.assertAlmostEqual(w7["cost_usd"], 9.35, places=6)

                    w_tot = w_span["total"]
                    self.assertEqual(w_tot["total_steps"], 4)
                    self.assertAlmostEqual(w_tot["cost_usd"], 12.55, places=6)
                    self.assertAlmostEqual(w_tot["by_pool"]["gemini"]["cost_usd"], 9.35, places=6)
                    self.assertAlmostEqual(w_tot["by_pool"]["partner"]["cost_usd"], 3.20, places=6)

                    m_fresh = engine.get_metrics(cid_fresh)
                    self.assertLess(m_fresh["valuation"]["conversation_age_s"], 5 * 3600)
                    self.assertAlmostEqual(m_fresh["valuation"]["cost_usd"], 1.28, places=6)

                    m_arch = engine.get_metrics(cid_arch)
                    self.assertEqual(m_arch["valuation"]["windows"]["5h"]["total_steps"], 0)
                    self.assertEqual(m_arch["valuation"]["windows"]["7d"]["total_steps"], 0)
                    self.assertAlmostEqual(m_arch["valuation"]["windows"]["total"]["cost_usd"], 1.50, places=6)
                finally:
                    engine.close()

                engine2 = MetricsEngine(brain_dir=brain, state_dir=state, as_of_date="2026-11-15")
                try:
                    m_all_24h = engine2.get_metrics(ALL_CONVERSATIONS_ID, window="24h")
                    v24 = m_all_24h["valuation"]
                    self.assertAlmostEqual(v24["windows"]["selected"]["cost_usd"], 4.23, places=6)
                    self.assertAlmostEqual(v24["windows"]["5h"]["cost_usd"], 4.23, places=6)
                    self.assertAlmostEqual(v24["windows"]["7d"]["cost_usd"], 10.63, places=6)

                    m_all_all = engine2.get_metrics(ALL_CONVERSATIONS_ID, window="all")
                    self.assertAlmostEqual(m_all_all["valuation"]["cost_usd"], 15.33, places=6)
                finally:
                    engine2.close()

    def test_match_any_specificity_independent_of_catalog_order(self) -> None:
        """Longer patterns like 'flash_lite' win over 'flash' regardless of JSON array order."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bundled = root / "pricing.json"
            bundled.write_text(
                json.dumps(
                    {
                        "credits_per_usd": 100,
                        "models": [
                            {
                                "id": "gemini-flash",
                                "label": "Flash",
                                "pool": "gemini",
                                "match_any": ["flash"],
                                "rates": {"input": 1.0, "cache_read": 0.1, "output": 5.0},
                            },
                            {
                                "id": "gemini-flash-lite",
                                "label": "Flash-Lite",
                                "pool": "gemini",
                                "match_any": ["flash-lite", "flash_lite"],
                                "rates": {"input": 0.2, "cache_read": 0.02, "output": 1.0},
                            },
                        ],
                    }
                ),
                encoding="utf-8",
            )
            cat = PricingCatalog(state_dir=root / "state", bundled_path=bundled)
            res = cat.resolve_model("Subagent · flash_lite")
            self.assertEqual(res.status, "priced")
            assert res.entry is not None
            self.assertEqual(res.entry.catalog_id, "gemini-flash-lite")

    def test_custom_substring_overrides_orchestrator_labels(self) -> None:
        """Custom substring rules take precedence over the built-in Orchestrator rule."""
        with tempfile.TemporaryDirectory() as tmp:
            state = Path(tmp) / "state"
            cat = PricingCatalog(state_dir=state, as_of_date="2026-11-15")
            cat.update_config(
                {
                    "action": "set_custom_model",
                    "pattern": "orchestrator (carbon) · planner",
                    "label": "Custom Planner Rate",
                    "match_mode": "substring",
                    "pool": "custom",
                    "rates": {"input": 9.0, "cache_read": 0.9, "output": 30.0},
                }
            )
            res = cat.resolve_model("Orchestrator (Carbon) · Planner")
            self.assertEqual(res.status, "priced")
            assert res.entry is not None
            self.assertEqual(res.entry.source, "custom")
            self.assertEqual(res.entry.label, "Custom Planner Rate")
            self.assertAlmostEqual(res.entry.rates["input"], 9.0, places=6)

    def test_catalog_override_preserves_upcoming_schedule_and_persists_after_effective_date(self) -> None:
        """Overriding current catalog rates keeps future schedule visible and never auto-reverts."""
        with tempfile.TemporaryDirectory() as tmp:
            state = Path(tmp) / "state"
            cat_pre = PricingCatalog(state_dir=state, as_of_date="2026-12-15")
            cat_pre.update_config(
                {
                    "action": "set_catalog_override",
                    "id": "gemini-flash",
                    "rates": {"input": 1.0, "cache_read": 0.1, "output": 5.0},
                }
            )
            entry_pre = cat_pre.resolve_model("Gemini 3 Flash").entry
            assert entry_pre is not None
            self.assertEqual(entry_pre.source, "override")
            self.assertAlmostEqual(entry_pre.rates["input"], 1.0, places=6)
            self.assertTrue(entry_pre.has_future_change)
            self.assertEqual(entry_pre.future_effective_date, "2027-01-01")
            self.assertAlmostEqual(entry_pre.future_rates["input"], 1.5, places=6)

            # After effective_date, user's explicit override remains active for current rates.
            cat_post = PricingCatalog(state_dir=state, as_of_date="2027-01-05")
            entry_post = cat_post.resolve_model("Gemini 3 Flash").entry
            assert entry_post is not None
            self.assertEqual(entry_post.source, "override")
            self.assertAlmostEqual(entry_post.rates["input"], 1.0, places=6)
            self.assertFalse(entry_post.has_future_change)

    def test_negative_orchestrator_savings_when_executor_exceeds_planner_rate(self) -> None:
        """If Executor rate > Planner rate, aggregate_valuation reports clean negative deltas."""
        with tempfile.TemporaryDirectory() as tmp:
            state = Path(tmp) / "state"
            cat = PricingCatalog(state_dir=state, as_of_date="2026-12-01")
            cat.update_config(
                {
                    "action": "set_catalog_override",
                    "id": "gemini-4-hydrogen",
                    "rates": {"input": 5.0, "cache_read": 0.5, "output": 20.0},
                }
            )
            agg = cat.aggregate_valuation(
                [
                    {
                        "model_name": "Orchestrator (Carbon) · Planner",
                        "steps_count": 1,
                        "input_tokens": 1_000_000,
                        "cache_read_tokens": 0,
                        "output_tokens": 0,
                    },
                    {
                        "model_name": "Orchestrator (Carbon) · Executor",
                        "steps_count": 1,
                        "input_tokens": 1_000_000,
                        "cache_read_tokens": 0,
                        "output_tokens": 0,
                    },
                ]
            )
            orch = agg["orchestrator"]
            # Actual: Carbon $4 + Hydrogen $5 = $9 vs counterfactual $8 => -$1 (-12.5%)
            self.assertAlmostEqual(orch["savings_usd"], -1.0, places=6)
            self.assertAlmostEqual(orch["savings_pct"], -12.5, places=4)

    def test_custom_pairings_multi_planner_and_cross_pool_orchestrator_savings(self) -> None:
        """Custom Planner/Executor pairings, multi-planner Executor rows, and intra/inter-pool breakdowns."""
        with tempfile.TemporaryDirectory() as tmp:
            state = Path(tmp) / "state"
            cat = PricingCatalog(state_dir=state, as_of_date="2026-11-15")

            # 1. Custom same-pool pairing: Neon Planner + Hydrogen Executor
            #    (1M in + 0 cache + 100k out):
            #    Neon = $3.0 + $1.5 = $4.50; Hydrogen = $1.5 + $0.75 = $2.25 => saved $2.25
            res_neon_exec = cat.resolve_model(
                "Executor · Gemini 4 Hydrogen (Medium)",
                counterfactual_model="Gemini 4 Neon (High)",
            )
            self.assertEqual(res_neon_exec.status, "priced")
            self.assertEqual(res_neon_exec.orchestrator_role, "executor")
            assert res_neon_exec.entry is not None and res_neon_exec.counterfactual_planner is not None
            self.assertEqual(res_neon_exec.entry.catalog_id, "gemini-4-hydrogen")
            self.assertEqual(res_neon_exec.counterfactual_planner.catalog_id, "gemini-4-neon")

            # 2. Multi-planner aggregation on the same Executor · Gemini 4 Hydrogen (Medium) row
            #    + Cross-pool pairing: Claude Opus 4.6 Planner (partner) -> Gemini 4 Hydrogen Executor (gemini)
            #      Opus (1M in + 100k out) = $4.0 + $2.0 = $6.00; Hydrogen = $2.25 => saved $3.75
            #    + Reverse cross-pool: Gemini 4 Neon Planner (gemini) -> Claude Sonnet 4.6 Executor (partner)
            #      Neon = $4.50; Sonnet (1M in + 100k out) = $2.0 + $1.0 = $3.00 => saved $1.50
            rows = [
                {
                    "model_name": "Planner · Gemini 4 Neon (High)",
                    "counterfactual_model": "",
                    "steps_count": 1,
                    "input_tokens": 1_000_000,
                    "cache_read_tokens": 0,
                    "output_tokens": 100_000,
                },
                {
                    "model_name": "Executor · Gemini 4 Hydrogen (Medium)",
                    "counterfactual_model": "Gemini 4 Neon (High)",
                    "steps_count": 1,
                    "input_tokens": 1_000_000,
                    "cache_read_tokens": 0,
                    "output_tokens": 100_000,
                },
                {
                    "model_name": "Executor · Gemini 4 Hydrogen (Medium)",
                    "counterfactual_model": "Claude Opus 4.6 (Thinking)",
                    "steps_count": 1,
                    "input_tokens": 1_000_000,
                    "cache_read_tokens": 0,
                    "output_tokens": 100_000,
                },
                {
                    "model_name": "Planner · Claude Opus 4.6 (Thinking)",
                    "counterfactual_model": "",
                    "steps_count": 1,
                    "input_tokens": 1_000_000,
                    "cache_read_tokens": 0,
                    "output_tokens": 100_000,
                },
                {
                    "model_name": "Executor · Claude Sonnet 4.6",
                    "counterfactual_model": "Gemini 4 Neon (High)",
                    "steps_count": 1,
                    "input_tokens": 1_000_000,
                    "cache_read_tokens": 0,
                    "output_tokens": 100_000,
                },
            ]
            scoped = cat.build_scoped_valuation(rows)

            # All pools total: Neon Planner $4.50 + Hydro(vs Neon) $2.25 + Hydro(vs Opus) $2.25 + Opus Planner $6.00 + Sonnet(vs Neon) $3.00 = $18.00
            self.assertAlmostEqual(scoped["cost_usd"], 18.00, places=6)
            all_orch = scoped["orchestrator"]
            self.assertTrue(all_orch["present"])
            self.assertEqual(all_orch["planner_steps"], 2)
            self.assertEqual(all_orch["executor_steps"], 3)
            # Counterfactual total: Neon $4.50 + Neon $4.50 + Opus $6.00 + Opus $6.00 + Neon $4.50 = $25.50
            # Actual total = $18.00 => net saved = $7.50 ($2.25 + $3.75 + $1.50)
            self.assertAlmostEqual(all_orch["savings_usd"], 7.50, places=6)
            self.assertEqual(
                all_orch["executor_labels"],
                ["Gemini 4 Hydrogen", "Claude Sonnet"],
            )

            # Per-model combined savings for Executor · Gemini 4 Hydrogen (Medium): $2.25 + $3.75 = $6.00
            hydro_bm = scoped["by_model"]["Executor · Gemini 4 Hydrogen (Medium)"]
            self.assertAlmostEqual(hydro_bm["cost_usd"], 4.50, places=6)
            self.assertAlmostEqual(hydro_bm["orchestrator_savings_usd"], 6.00, places=6)
            self.assertEqual(
                hydro_bm["counterfactual_label"],
                "Gemini 4 Neon / Claude Opus",
            )

            # Google pool ("gemini"): spend = Neon $4.50 + Hydro $2.25 + Hydro $2.25 = $9.00
            gem_val = scoped["by_pool"]["gemini"]
            self.assertAlmostEqual(gem_val["cost_usd"], 9.00, places=6)
            gem_orch = gem_val["orchestrator"]
            self.assertEqual(gem_orch["planner_steps"], 1)
            self.assertEqual(gem_orch["executor_steps"], 1)  # intra-pool only
            self.assertAlmostEqual(gem_orch["savings_usd"], 2.25, places=6)
            self.assertTrue(gem_orch["inter_pool"]["present"])
            # Offloaded from Google (Neon Planner -> Sonnet Executor in partner)
            self.assertEqual(gem_orch["inter_pool"]["offloaded"]["steps"], 1)
            self.assertAlmostEqual(gem_orch["inter_pool"]["offloaded"]["avoided_cost_usd"], 4.50, places=6)
            self.assertAlmostEqual(gem_orch["inter_pool"]["offloaded"]["spent_elsewhere_usd"], 3.00, places=6)
            self.assertAlmostEqual(gem_orch["inter_pool"]["offloaded"]["net_savings_usd"], 1.50, places=6)
            self.assertEqual(gem_orch["inter_pool"]["offloaded"]["target_pools"], ["partner"])
            # Absorbed into Google (Hydrogen Executor running for Opus Planner in partner)
            self.assertEqual(gem_orch["inter_pool"]["absorbed"]["steps"], 1)
            self.assertAlmostEqual(gem_orch["inter_pool"]["absorbed"]["spent_cost_usd"], 2.25, places=6)
            self.assertAlmostEqual(gem_orch["inter_pool"]["absorbed"]["avoided_elsewhere_usd"], 6.00, places=6)
            self.assertAlmostEqual(gem_orch["inter_pool"]["absorbed"]["net_savings_usd"], 3.75, places=6)
            self.assertEqual(gem_orch["inter_pool"]["absorbed"]["source_pools"], ["partner"])

            # 3rd-Party pool ("partner"): spend = Opus $6.00 + Sonnet $3.00 = $9.00
            par_val = scoped["by_pool"]["partner"]
            self.assertAlmostEqual(par_val["cost_usd"], 9.00, places=6)
            par_orch = par_val["orchestrator"]
            self.assertEqual(par_orch["planner_steps"], 1)
            self.assertEqual(par_orch["executor_steps"], 0)
            self.assertAlmostEqual(par_orch["savings_usd"], 0.0, places=6)
            self.assertTrue(par_orch["inter_pool"]["present"])
            self.assertEqual(par_orch["inter_pool"]["offloaded"]["steps"], 1)
            self.assertAlmostEqual(par_orch["inter_pool"]["offloaded"]["avoided_cost_usd"], 6.00, places=6)
            self.assertAlmostEqual(par_orch["inter_pool"]["offloaded"]["spent_elsewhere_usd"], 2.25, places=6)
            self.assertAlmostEqual(par_orch["inter_pool"]["offloaded"]["net_savings_usd"], 3.75, places=6)
            self.assertEqual(par_orch["inter_pool"]["absorbed"]["steps"], 1)
            self.assertAlmostEqual(par_orch["inter_pool"]["absorbed"]["spent_cost_usd"], 3.00, places=6)
            self.assertAlmostEqual(par_orch["inter_pool"]["absorbed"]["avoided_elsewhere_usd"], 4.50, places=6)
            self.assertAlmostEqual(par_orch["inter_pool"]["absorbed"]["net_savings_usd"], 1.50, places=6)

    def test_orchestrator_suffix_worker_paren_and_opaque_slug_guards(self) -> None:
        """Explicit suffix/worker-paren orchestrator labels price accurately; opaque slugs stay unpriced unless overridden."""
        with tempfile.TemporaryDirectory() as tmp:
            state = Path(tmp) / "state"
            cat = PricingCatalog(state_dir=state, as_of_date="2026-12-01")

            res_neon_slug = cat.resolve_model("gemini-pro-orchestrator-neon")
            self.assertEqual(res_neon_slug.status, "priced")
            self.assertEqual(res_neon_slug.orchestrator_role, "planner")
            assert res_neon_slug.entry is not None
            self.assertEqual(res_neon_slug.entry.catalog_id, "gemini-4-neon")

            res_sub_neon_slug = cat.resolve_model("Subagent · gemini-pro-orchestrator-neon")
            self.assertEqual(res_sub_neon_slug.status, "priced")
            self.assertIsNone(res_sub_neon_slug.orchestrator_role)
            assert res_sub_neon_slug.entry is not None
            self.assertEqual(res_sub_neon_slug.entry.catalog_id, "gemini-4-neon")

            res_hydro_orch = cat.resolve_model(
                "Gemini 4 Hydrogen (Orchestrator)",
                counterfactual_model="Gemini 4 Neon (High)",
            )
            self.assertEqual(res_hydro_orch.status, "priced")
            self.assertEqual(res_hydro_orch.orchestrator_role, "executor")
            assert res_hydro_orch.entry is not None
            self.assertEqual(res_hydro_orch.entry.catalog_id, "gemini-4-hydrogen")
            assert res_hydro_orch.counterfactual_planner is not None
            self.assertEqual(res_hydro_orch.counterfactual_planner.catalog_id, "gemini-4-neon")

            res_helium_slug = cat.resolve_model("gemini-pro-orchestrator-helium")
            self.assertEqual(res_helium_slug.status, "priced")
            self.assertEqual(res_helium_slug.orchestrator_role, "planner")
            assert res_helium_slug.entry is not None
            self.assertEqual(res_helium_slug.entry.catalog_id, "gemini-helium")

            res_sub_helium_slug = cat.resolve_model("Subagent · gemini-pro-orchestrator-helium")
            self.assertEqual(res_sub_helium_slug.status, "priced")
            self.assertIsNone(res_sub_helium_slug.orchestrator_role)
            assert res_sub_helium_slug.entry is not None
            self.assertEqual(res_sub_helium_slug.entry.catalog_id, "gemini-helium")

            res_helium_orch = cat.resolve_model(
                "Gemini Helium (Orchestrator)",
                counterfactual_model="Gemini 4 Neon (High)",
            )
            self.assertEqual(res_helium_orch.status, "priced")
            self.assertEqual(res_helium_orch.orchestrator_role, "executor")
            assert res_helium_orch.entry is not None
            self.assertEqual(res_helium_orch.entry.catalog_id, "gemini-helium")
            assert res_helium_orch.counterfactual_planner is not None
            self.assertEqual(res_helium_orch.counterfactual_planner.catalog_id, "gemini-4-neon")

            helium_exec_val = cat.value_model_group(
                "Executor · Gemini Helium (High)",
                1,
                1_000_000,
                0,
                0,
                counterfactual_model="Gemini 4 Neon (High)",
            )
            self.assertEqual(helium_exec_val["status"], "priced")
            self.assertEqual(helium_exec_val["catalog_id"], "gemini-helium")
            self.assertEqual(helium_exec_val["orchestrator_role"], "executor")
            self.assertAlmostEqual(helium_exec_val["cost_usd"], 1.5, places=6)
            self.assertAlmostEqual(helium_exec_val["orchestrator_savings_usd"], 1.5, places=6)

            for opaque_planner in (
                "gemini-pro-orchestrator",
                "Gemini Pro Orchestrator",
                "Planner · Gemini Pro Orchestrator",
                "Subagent · Gemini Pro Orchestrator",
            ):
                res_op = cat.resolve_model(opaque_planner)
                self.assertEqual(res_op.status, "unpriced", opaque_planner)
                self.assertIsNone(res_op.entry, opaque_planner)

            for opaque_worker in (
                "gemini-flash-worker-agy",
                "Gemini Flash Worker",
                "Executor · Gemini Flash Worker",
                "Subagent · Gemini Flash Worker",
            ):
                res_ow = cat.resolve_model(
                    opaque_worker, counterfactual_model="Gemini Pro Orchestrator"
                )
                self.assertEqual(res_ow.status, "unpriced", opaque_worker)
                self.assertIsNone(res_ow.entry, opaque_worker)
                self.assertIsNone(res_ow.counterfactual_planner, opaque_worker)

            # Executor against an explicit opaque planner counterfactual does not fall back to Carbon
            res_exec_vs_opaque = cat.resolve_model(
                "Executor · Gemini 4 Hydrogen (High)",
                counterfactual_model="Gemini Pro Orchestrator",
            )
            self.assertEqual(res_exec_vs_opaque.status, "priced")
            assert res_exec_vs_opaque.entry is not None
            self.assertEqual(res_exec_vs_opaque.entry.catalog_id, "gemini-4-hydrogen")
            self.assertIsNone(res_exec_vs_opaque.counterfactual_planner)

            # User custom pricing still takes precedence over opaque slug guards
            cat.update_config(
                {
                    "action": "set_custom_model",
                    "pattern": "Gemini Flash Worker",
                    "label": "Custom Worker",
                    "match_mode": "exact",
                    "pool": "custom",
                    "rates": {"input": 1.0, "cache_read": 0.1, "output": 5.0},
                }
            )
            res_custom = cat.resolve_model("Gemini Flash Worker")
            self.assertEqual(res_custom.status, "priced")
            assert res_custom.entry is not None
            self.assertEqual(res_custom.entry.label, "Custom Worker")


if __name__ == "__main__":
    unittest.main()
