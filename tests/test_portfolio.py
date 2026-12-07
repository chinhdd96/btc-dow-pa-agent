import json
import math
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

import config
from modules import portfolio_research as research
from modules import quant_data
from modules.portfolio_engine import Portfolio, new_state
from modules.portfolio_store import PortfolioStore, writer_lock
from modules.portfolio_worker import _defer_message, _paper_tick, _portfolio_status
from modules.paper_champion import interval_td
from modules.strategy_spec import normalize_spec


SPEC = normalize_spec({
    "name": "fixture",
    "entry_long": [{"ind": "close", "op": "gt", "value": 0}],
    "exit": {"atr_stop": 2, "reward_r": 2, "leverage": 2},
})


class PortfolioTests(unittest.TestCase):
    def test_wallet_rejects_second_fill_when_margin_is_unavailable(self):
        portfolio = Portfolio(new_state(("AAA", "BBB"), 1000))
        for symbol in ("AAA", "BBB"):
            portfolio.signal(symbol, side=1, atr=1.0, spec=SPEC, signal_time=0, fill_time=60_000)
        with patch.object(config, "MAX_MARGIN_FRACTION", 0.6):
            self.assertTrue(portfolio.fill("AAA", 60_000, 100))
            self.assertFalse(portfolio.fill("BBB", 60_000, 100))
        self.assertEqual(portfolio.state["entries"], 1)
        self.assertGreater(portfolio.available, 0)
        portfolio.funding("AAA", 60_000, 0.001)
        cash = portfolio.state["cash"]
        portfolio.funding("AAA", 60_000, 0.001)
        self.assertEqual(portfolio.state["cash"], cash)
        portfolio.close("AAA", 120_000, "TP", 104)
        self.assertAlmostEqual(portfolio.state["cash"] - 1000, portfolio.closed[0]["pnl"])

    def test_review_boundary_survives_restart_and_backup(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            with self.assertRaises(RuntimeError):
                PortfolioStore(path, ("AAA", "BBB"), create=False)
            with writer_lock(path):
                store = PortfolioStore(path, ("AAA", "BBB"), create=True)
                store.save({**store.state, "champion": SPEC, "version": 1}, end_entry=0, report={})
                for i in range(1, 12):
                    portfolio = Portfolio(deepcopy(store.state))
                    symbol = ("AAA", "BBB")[i % 2]
                    portfolio.signal(symbol, side=1, atr=1.0, spec=SPEC, signal_time=i, fill_time=i + 1)
                    self.assertTrue(portfolio.fill(symbol, i + 1, 100))
                    if i != 10:
                        portfolio.close(symbol, i + 2, "TP", 104)
                    store.save(portfolio.state, portfolio.opened, portfolio.closed)
                    if i == 9:
                        self.assertIsNone(store.next_review())
                        store.db.close()
                        store = PortfolioStore(path, ("AAA", "BBB"), create=False)
                    elif i == 10:
                        self.assertEqual(store.next_review(), 10)
                self.assertEqual(store.next_review(), 10)
                batch = store.review_context(10)
                self.assertEqual(batch["closed_count"], 9)
                self.assertEqual([entry["entry_seq"] for entry in batch["entries"]], list(range(1, 11)))
                store.save(store.state, end_entry=10, report={"decision": "KEEP"})
                store.backup()
                store.db.close()
            (path / "portfolio.backup.sqlite3").replace(path / "portfolio.sqlite3")
            store = PortfolioStore(path, ("AAA", "BBB"), create=False)
            self.assertEqual(store.state["entries"], 11)
            self.assertIsNone(store.next_review())
            self.assertIn("position", store.state["markets"]["AAA"])
            store.db.close()

    def test_aligned_backtest_charges_same_wallet(self):
        times = pd.date_range("2026-10-01", periods=10, freq=interval_td(), tz="UTC")
        raw = pd.DataFrame({
            "open_time": times, "open": 100.0, "high": 104.5, "low": 99.0,
            "close": 103.0, "atr": 1.0, "funding_event_rate": np.nan,
        }).set_index("open_time", drop=False)
        with patch.object(config, "MAX_MARGIN_FRACTION", 0.75):
            report = research.simulate({"AAA": raw, "BBB": raw}, SPEC, times[1:], math.inf)
        self.assertGreater(report["symbols"]["AAA"]["trades"], 0)
        self.assertEqual(report["symbols"]["BBB"]["trades"], 0)
        self.assertGreater(report["costs"], 0)
        self.assertAlmostEqual(report["gross_pnl"], report["net_pnl"] + report["costs"])
        self.assertAlmostEqual(report["net_pnl"], report["symbols"]["AAA"]["pnl"])

    def test_daily_warmup_and_incomplete_bias(self):
        times = pd.date_range("2026-01-01", periods=75, freq="D", tz="UTC")
        raw = pd.DataFrame({"open_time": times, "close": range(1, 76)})
        calls = []

        def feed(interval, days, symbol):
            calls.append((interval, days))
            return raw

        enriched = quant_data.enrich_multi_timeframe(raw, "AAA", 14, fetch_higher=feed, strict=True)
        self.assertTrue(pd.isna(enriched.iloc[25]["htf1d_bull"]))
        self.assertTrue(enriched.iloc[-1]["htf1d_bull"])
        self.assertGreaterEqual(dict(calls)["1d"], 60)

    def test_prompt_review_rejects_references_outside_input(self):
        response = {
            "summary": "Thin sample", "insufficient_evidence": True,
            "findings": [
                {"text": "Realized count known", "evidence_refs": ["batch"]},
                {"text": "Invented", "evidence_refs": ["entry:999"]},
            ],
        }
        with patch.object(research, "_llm_chat", return_value=response):
            report = research._review({"decision": "KEEP", "evidence": {"batch": {"closed_count": 3}}})
        self.assertTrue(report["insufficient_evidence"])
        self.assertEqual(len(report["findings"]), 1)

    def test_genesis_keeps_valid_spec_without_paper_evidence(self):
        candidate = {"spec": research._SPEC_EXAMPLE, "evidence_refs": ["entry:99"]}
        response = {"variants": [candidate], "insufficient_evidence": True}
        with patch.object(research, "_llm_chat", return_value=response):
            result = research._propose(("AAA",), {"entries": []}, None, {"AAA": {"bars": 800}})
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]["evidence_refs"], [])

    def test_invalid_llm_review_is_advisory(self):
        response = {"summary": "Missing required boolean"}
        with patch.object(research, "_llm_chat", return_value=response):
            review = research._review({"decision": "PROMOTE", "evidence": {}})
        self.assertEqual(review["status"], "unavailable")
        self.assertEqual(review["next_hypotheses"], [])

    def test_research_runs_holdout_after_candidate_selection(self):
        times = pd.date_range("2026-10-01", periods=1000, freq=interval_td(), tz="UTC")
        frame = pd.DataFrame({
            "open_time": times, "open": 100.0, "high": 104.5, "low": 99.0,
            "close": 103.0, "atr": 1.0, "funding_event_rate": np.nan,
        })
        context = {"entries": [], "end_entry": 0, "markets": {}}
        with patch.object(research.MarketData, "frame", return_value=frame), patch.object(research, "_genesis_baselines", return_value=[]):
            with patch.object(research, "prepared", side_effect=lambda data, spec: data.set_index("open_time", drop=False)):
                with patch.object(research, "_propose", return_value=[{"spec": SPEC}]):
                    with patch.object(research, "_llm_chat", return_value=None):
                        selected, report = research.research(new_state(("AAA", "BBB"), 1000), context)
        self.assertEqual(selected, SPEC)
        self.assertEqual(report["decision"], "PROMOTE")
        self.assertEqual(report["review"]["status"], "unavailable")
        self.assertLess(report["validation_window"][-1], report["holdout_window"][0])
        self.assertEqual(set(report["evidence"]["holdout:challenger"]["symbols"]), {"AAA", "BBB"})

    @staticmethod
    def _metrics(trades, net, costs, score):
        return {"trade_count": trades, "net_return_pct": net / 10, "profit_factor": 1.5 if net > 0 else 0.8,
                "score": score, "net_pnl": net, "costs": costs, "gross_pnl": net + costs}

    def test_genesis_holdout_failure_returns_diagnostics(self):
        stamps = pd.date_range("2026-10-01", periods=1000, freq=interval_td(), tz="UTC")
        frame = pd.DataFrame({"open_time": stamps, "close": 100.0})
        good_fold = self._metrics(10, 5.0, 2.0, 3)
        bad_holdout = self._metrics(40, -30.0, 25.0, -20)

        def fake_simulate(data, spec, times, deadline):
            return bad_holdout if len(times) > 100 else good_fold

        self.assertEqual(len(research._genesis_baselines()), 3)
        with patch.object(research.MarketData, "frame", return_value=frame), patch.object(research, "_propose", return_value=[]):
            with patch.object(research, "prepared"), patch.object(research, "simulate", side_effect=fake_simulate):
                selected, report = research.research(new_state(("AAA",), 1000), {"entries": [], "end_entry": 0, "markets": {}})
        self.assertIsNone(selected)
        self.assertEqual(report["decision"], "DEFER")
        self.assertEqual(report["reason"], "holdout_gate_failed")
        self.assertEqual(report["evidence"]["holdout:challenger"], bad_holdout)
        self.assertEqual(len(report["evidence"]["validation"]), 3)
        message = _defer_message(report, 30)
        self.assertIn("holdout_gate_failed", message)
        self.assertIn("Holdout: 40 lệnh", message)
        self.assertIn("phí+trượt 25.00", message)

    def test_genesis_cost_drag_skips_holdout_and_feeds_back_to_llm(self):
        stamps = pd.date_range("2026-10-01", periods=1000, freq=interval_td(), tz="UTC")
        frame = pd.DataFrame({"open_time": stamps, "close": 100.0})
        cost_drag = self._metrics(30, -4.0, 9.0, -2)
        with patch.object(research.MarketData, "frame", return_value=frame), patch.object(research, "_propose", return_value=[]) as propose:
            with patch.object(research, "prepared"), patch.object(research, "simulate", return_value=cost_drag) as simulate:
                selected, report = research.research(new_state(("AAA",), 1000), {"entries": [], "end_entry": 0, "markets": {}})
        self.assertIsNone(selected)
        self.assertEqual(report["decision"], "DEFER")
        self.assertEqual(report["reason"], "no_validation_qualified")
        self.assertNotIn("holdout:challenger", report["evidence"])
        self.assertEqual(simulate.call_count, 3 * config.WF_FOLDS)
        rows = report["evidence"]["validation"]
        self.assertTrue(all(row["verdict"] == ["costs_exceed_edge", "unstable_across_folds"] for row in rows))
        self.assertEqual(report["rounds"], 2)
        feedback = propose.call_args_list[1].args[1]["this_run_failed_candidates"]
        self.assertEqual(len(feedback), 3)
        self.assertIn("costs_exceed_edge", feedback[0]["verdict"])
        self.assertIn("conditions", feedback[0])
        self.assertIn("ròng -16.00", _defer_message(report, 30))

    def test_feedback_round_evaluates_only_new_candidates(self):
        stamps = pd.date_range("2026-10-01", periods=1000, freq=interval_td(), tz="UTC")
        frame = pd.DataFrame({"open_time": stamps, "close": 100.0})
        weak = self._metrics(30, -4.0, 9.0, -2)
        good = self._metrics(10, 5.0, 2.0, 3)
        fresh = {"spec": research._SPEC_EXAMPLE, "hypothesis": "slower trend entries"}

        def fake_simulate(data, spec, times, deadline):
            if len(times) > 100:
                return self._metrics(20, 12.0, 6.0, 8)
            return good if spec == fresh["spec"] else weak

        with patch.object(research.MarketData, "frame", return_value=frame), patch.object(research, "_genesis_baselines", return_value=[{"spec": SPEC}]):
            with patch.object(research, "_propose", side_effect=[[{"spec": SPEC}], [fresh, {"spec": SPEC}]]):
                with patch.object(research, "prepared"), patch.object(research, "simulate", side_effect=fake_simulate):
                    with patch.object(research, "_llm_chat", return_value=None):
                        selected, report = research.research(new_state(("AAA",), 1000), {"entries": [], "end_entry": 0, "markets": {}})
        self.assertEqual(report["decision"], "PROMOTE")
        self.assertEqual(selected, fresh["spec"])
        self.assertEqual(report["rounds"], 2)
        self.assertEqual(len(report["evidence"]["validation"]), 2)

    def test_prompt_includes_cost_model(self):
        with patch.object(research, "_llm_chat", return_value={"variants": [{"spec": research._SPEC_EXAMPLE}]}) as chat:
            research._propose(("AAA",), {"entries": []}, None, {})
        prompt = json.loads(chat.call_args.args[1])
        self.assertEqual(prompt["costs"]["round_trip_pct_of_notional"],
                         round(200 * (config.FEE_RATE + config.SLIPPAGE_RATE), 4))
        self.assertIn("costs_exceed_edge", prompt["task"])

    def test_llm_proposal_repairs_invalid_response_before_evaluating(self):
        valid = {"variants": [{"spec": research._SPEC_EXAMPLE}]}
        with patch.object(research, "_llm_chat", side_effect=[None, valid]) as chat:
            rows = research._propose(("AAA",), {"entries": []}, None, {})
        self.assertEqual(len(rows), 1)
        self.assertEqual(chat.call_count, 2)
        self.assertGreater(chat.call_args.kwargs["max_tokens"], config.LLM_MAX_COMPLETION_TOKENS)

    def test_telegram_status_runs_without_champion_once_per_boundary(self):
        state = new_state(("AAA", "BBB"), 1000)
        boundary = 3600
        with patch.object(config, "CANDLE_CLOSE_GRACE_SECONDS", 5):
            checked_at, message = _portfolio_status(state, boundary + 5, 900, researching=True)
            self.assertEqual(checked_at, boundary)
            self.assertIn("Chưa có Champion | Đang research", message)
            self.assertIn("1000.00 USDT", message)
            state["telegram_status_boundary"] = checked_at
            self.assertIsNone(_portfolio_status(state, boundary + 904, 900, researching=False))
            _, next_message = _portfolio_status(state, boundary + 905, 900, researching=False)
            self.assertIn("Chờ research", next_message)

    def test_telegram_status_counts_processed_markets(self):
        state = new_state(("AAA", "BBB"), 1000)
        state.update(champion=SPEC, version=1)
        state["markets"]["AAA"]["last_candle"] = 2700 * 1000
        with patch.object(config, "CANDLE_CLOSE_GRACE_SECONDS", 5):
            _, message = _portfolio_status(state, 3605, 900, researching=False)
        self.assertIn("Champion v1 | Nến đã xử lý: 1/2 cặp", message)

    def test_paper_tick_applies_simultaneous_opens_in_configured_order(self):
        state = new_state(("BBB", "AAA"), 1000)
        state.update(champion=SPEC, version=1)

        def fake_market_event(symbol, *_):
            main = (0, 101.0, 99.0, 100.0, 1.0, 1.0, 1, 1, {}, True, "")
            return [(900_000, "open", symbol, 100.0), (900_000, "main", symbol, main)]

        with patch("modules.portfolio_worker._market_events", side_effect=fake_market_event):
            with patch.object(config, "MAX_MARGIN_FRACTION", 0.6):
                with ThreadPoolExecutor(max_workers=2) as pool:
                    engine = _paper_tick(state, None, pool)
        self.assertEqual([entry["symbol"] for entry in engine.opened], ["BBB"])
