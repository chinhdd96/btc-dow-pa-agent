import json
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd

import config
from modules import llm_researcher, portfolio_replay, quant_data
from modules.paper_champion import interval_td
from modules.portfolio_history import HistoryStore, intervals
from modules.portfolio_research import ProposalError
from modules.portfolio_store import PortfolioStore
from modules.strategy_spec import normalize_spec

SYMBOLS = ("AAA", "BBB")
SPEC = normalize_spec({
    "name": "fixture",
    "entry_long": [{"ind": "close", "op": "gt", "value": 0}],
    "exit": {"atr_stop": 1, "reward_r": 1, "leverage": 2},
})
STEP = int(interval_td().total_seconds() * 1000)


def write_history(directory: Path, days: int = 60) -> int:
    """Synthetic cached history ending at the last closed bar; returns its open time."""
    history = HistoryStore(directory)
    last = int(time.time() * 1000) // STEP * STEP - STEP
    stamps = pd.date_range(end=pd.Timestamp(last, unit="ms", tz="UTC"), periods=days * 96, freq=interval_td())
    for seed, symbol in enumerate(SYMBOLS):
        rng = np.random.default_rng(seed)
        close = 100 * np.exp(np.cumsum(rng.normal(0, 0.004, len(stamps))))
        frame = pd.DataFrame({
            "open_time": stamps, "open": np.r_[close[0], close[:-1]], "close": close,
            "volume": 10.0, "quote_volume": 1000.0, "taker_buy_quote": 500.0,
        })
        frame["high"] = frame[["open", "close"]].max(axis=1) * 1.002
        frame["low"] = frame[["open", "close"]].min(axis=1) * 0.998
        for interval in intervals():
            bars = frame.resample(interval_td(interval), on="open_time").agg({
                "open": "first", "high": "max", "low": "min", "close": "last",
                "volume": "sum", "quote_volume": "sum", "taker_buy_quote": "sum",
            }).reset_index()
            bars["open_time"] = bars.open_time.astype("int64") // 1_000_000
            history._write(symbol, interval, bars)
        funding = pd.DataFrame({"funding_time": [int(t.value // 1_000_000) for t in stamps[::32]],
                                "funding_event_rate": 0.0001})
        history._write(symbol, "funding", funding)
    return last


class FakeResearch:
    """Promotes SPEC at genesis and keeps it afterwards; records what each call could see."""

    def __init__(self, store_ref, stop_after=None, shutdown=None):
        self.store_ref = store_ref
        self.calls = []
        self.stop_after = stop_after
        self.shutdown = shutdown

    def __call__(self, state, context, *, frames, review):
        cursor = self.store_ref[0].state["replay"]["cursor_ms"]
        newest = max(int(frame.open_time.iloc[-1].value // 1_000_000) for frame in frames.values())
        self.calls.append((cursor, newest, review, context["end_entry"]))
        if self.stop_after and len(self.calls) >= self.stop_after:
            self.shutdown.set()
        if state["champion"] is None:
            return SPEC, {"decision": "PROMOTE", "reason": "fixture", "review": {}}
        return None, {"decision": "KEEP", "reason": "fixture", "review": {}}


def run_replay(directory: Path, *, stop_after=None):
    store_ref = [None]
    shutdown = threading.Event()
    fake = FakeResearch(store_ref, stop_after, shutdown)
    with patch.object(config, "PORTFOLIO_REPLAY_DAYS", 1000), patch.object(config, "REVIEW_EVERY_N_ENTRIES", 10), \
            patch.object(HistoryStore, "sync"), patch.object(portfolio_replay, "research", fake), \
            patch.object(config, "MAX_MARGIN_FRACTION", 0.2):
        store = PortfolioStore(directory, SYMBOLS, create=True)
        store_ref[0] = store
        try:
            portfolio_replay.run_replay(store, shutdown, Mock())
            state = store.state
            entries = store.db.execute("SELECT COUNT(*) FROM entries").fetchone()[0]
            reviews = store.db.execute("SELECT COUNT(*) FROM reviews").fetchone()[0]
        finally:
            store.db.close()
    return state, entries, reviews, fake.calls


class ReplayTests(unittest.TestCase):
    def test_replay_trades_reviews_and_hands_off_without_lookahead(self):
        with tempfile.TemporaryDirectory() as folder:
            last = write_history(Path(folder))
            state, entries, reviews, calls = run_replay(Path(folder))
        self.assertEqual(state["replay"]["status"], "done")
        self.assertEqual(state["champion"], SPEC)
        self.assertGreater(state["entries"], 20)
        self.assertEqual(entries, state["entries"])
        self.assertEqual(reviews, len(calls))
        self.assertGreaterEqual(len(calls), 3)
        for cursor, newest, review, _ in calls:
            self.assertLessEqual(newest + STEP, cursor)
            self.assertFalse(review)
        self.assertEqual([call[3] for call in calls], [10 * i for i in range(len(calls))])
        self.assertEqual(state["replay"]["cursor_ms"], last + STEP)
        for market in state["markets"].values():
            self.assertEqual(market["last_candle"], last)
            if market.get("position"):
                self.assertEqual(market["last_minute"], last + STEP - 60_000)
        self.assertFalse(portfolio_replay.needs_replay(state))

    def test_interrupted_replay_resumes_to_the_same_result(self):
        with tempfile.TemporaryDirectory() as one, tempfile.TemporaryDirectory() as two:
            write_history(Path(one))
            write_history(Path(two))
            full, *_ = run_replay(Path(one))
            partial, *_ = run_replay(Path(two), stop_after=2)
            self.assertEqual(partial["replay"]["status"], "running")
            resumed, entries, _, _ = run_replay(Path(two))
        self.assertEqual(resumed["replay"]["status"], "done")
        self.assertEqual(resumed["entries"], full["entries"])
        self.assertAlmostEqual(resumed["cash"], full["cash"])
        self.assertEqual(entries, full["entries"])

    def test_replay_only_starts_on_an_empty_portfolio(self):
        empty = {"entries": 0, "champion": None, "markets": {"AAA": {}}}
        with patch.object(config, "PORTFOLIO_REPLAY_DAYS", 365):
            self.assertTrue(portfolio_replay.needs_replay(empty))
            self.assertFalse(portfolio_replay.needs_replay({**empty, "entries": 3}))
            self.assertFalse(portfolio_replay.needs_replay({**empty, "champion": SPEC}))
            self.assertTrue(portfolio_replay.needs_replay({**empty, "entries": 3, "replay": {"status": "running"}}))
            self.assertFalse(portfolio_replay.needs_replay({**empty, "champion": SPEC, "replay": {"status": "done"}}))
            # A replay that ended without ever trading starts over
            self.assertTrue(portfolio_replay.needs_replay({**empty, "replay": {"status": "done"}}))
        with patch.object(config, "PORTFOLIO_REPLAY_DAYS", 0):
            self.assertFalse(portfolio_replay.needs_replay(empty))


    def test_llm_failure_waits_at_the_same_simulated_time(self):
        with tempfile.TemporaryDirectory() as folder:
            write_history(Path(folder))
            store_ref = [None]
            fake = FakeResearch(store_ref)
            outcomes = iter([ProposalError("down"), ProposalError("down")])
            salts = []

            def flaky(state, context, **kwargs):
                salts.append(llm_researcher.cache_salt)
                if (error := next(outcomes, None)) is not None:
                    llm_researcher.last_failure, llm_researcher.last_failure_detail = "http", "HTTP 400: json_validate_failed"
                    fake.calls.append((store_ref[0].state["replay"]["cursor_ms"], None, None, None))
                    raise error
                return fake(state, context, **kwargs)

            notifier = Mock()
            with patch.object(config, "PORTFOLIO_REPLAY_DAYS", 1000), patch.object(config, "REVIEW_EVERY_N_ENTRIES", 10), \
                    patch.object(HistoryStore, "sync"), patch.object(portfolio_replay, "research", flaky), \
                    patch.object(portfolio_replay, "LLM_RETRY_BASE_SECONDS", 0):
                store = PortfolioStore(Path(folder), SYMBOLS, create=True)
                store_ref[0] = store
                try:
                    portfolio_replay.run_replay(store, threading.Event(), notifier)
                    start = store.state["replay"]["start_ms"]
                    champion = store.state["champion"]
                finally:
                    store.db.close()
        self.assertEqual([call[0] for call in fake.calls[:3]], [start, start, start])
        self.assertEqual(champion, SPEC)
        self.assertEqual(salts[:3], ["", "retry1", "retry2"])
        sent = " ".join(str(call.args[0]) for call in notifier.send.call_args_list)
        self.assertIn("AI lỗi lần 1", sent)
        self.assertIn("json_validate_failed", sent)
        self.assertIn("AI hoạt động lại sau 2 lần lỗi", sent)

    def test_unfinished_replay_without_trades_restarts_from_the_beginning(self):
        with tempfile.TemporaryDirectory() as folder:
            write_history(Path(folder))
            with patch.object(config, "PORTFOLIO_REPLAY_DAYS", 1000):
                store = PortfolioStore(Path(folder), SYMBOLS, create=True)
                try:
                    store.save({**store.state, "replay": {"status": "running", "start_ms": 1, "cursor_ms": 999,
                                                          "retry_at_ms": 5000}})
                    replay = portfolio_replay.Replay(store, threading.Event(), Mock())
                    with patch.object(HistoryStore, "sync"):
                        replay.start()
                    meta = store.state["replay"]
                finally:
                    store.db.close()
        self.assertEqual(meta["cursor_ms"], meta["start_ms"])
        self.assertGreater(meta["start_ms"], 999)
        self.assertIsNone(meta["retry_at_ms"])


class HistoryTests(unittest.TestCase):
    def test_sync_is_incremental_and_fills_gaps(self):
        start = 1_700_000_100_000 // STEP * STEP

        def kline(stamp):
            return [stamp, "1", "2", "0.5", "1.5", "10", stamp + STEP - 1, "15", 3, "4", "5", "0"]

        requests_seen = []

        def fake_get(path, params):
            requests_seen.append((path, params["startTime"]))
            if path == "/fapi/v1/fundingRate":
                return []
            if params["interval"] != config.TIMEFRAME_MAIN:
                return []
            stamps = [start, start + STEP, start + 3 * STEP]  # one missing bar
            return [kline(s) for s in stamps if params["startTime"] <= s < params["endTime"]]

        with tempfile.TemporaryDirectory() as folder, patch.object(quant_data, "_get", side_effect=fake_get), \
                patch("modules.portfolio_history.time.sleep"):
            history = HistoryStore(Path(folder))
            end = start + 10 * STEP
            history.sync(("AAA",), start, end)
            history.sync(("AAA",), start, end)
            candles = history.candles("AAA", config.TIMEFRAME_MAIN)
        main_requests = [s for p, s in requests_seen if p == "/fapi/v1/klines"][::len(intervals())]
        self.assertEqual(main_requests, [start, start + 4 * STEP])
        self.assertEqual(len(candles), 4)
        gap = candles.iloc[2]
        self.assertEqual((gap.open, gap.close, gap.volume), (1.5, 1.5, 0.0))


class LLMTests(unittest.TestCase):
    @staticmethod
    def response(status, body=None, headers=None):
        mock = Mock(status_code=status, headers=headers or {})
        mock.json.return_value = body
        mock.raise_for_status.return_value = None
        return mock

    def test_rate_limit_waits_then_caches_the_answer(self):
        body = {"choices": [{"finish_reason": "stop", "message": {"content": json.dumps({"ok": True})}}]}
        with tempfile.TemporaryDirectory() as folder, patch.object(config, "LLM_API_KEY", "key"), \
                patch.object(llm_researcher.requests, "post",
                             side_effect=[self.response(429, headers={"Retry-After": "7"}), self.response(200, body)]) as post, \
                patch.object(llm_researcher.time, "sleep") as sleep:
            llm_researcher.set_response_cache(Path(folder) / "cache.sqlite3")
            try:
                first = llm_researcher._llm_chat("system", "user")
                second = llm_researcher._llm_chat("system", "user")
            finally:
                llm_researcher.set_response_cache(None)
        self.assertEqual(first, {"ok": True})
        self.assertEqual(second, {"ok": True})
        self.assertEqual(post.call_count, 2)
        sleep.assert_called_once_with(7.0)

    def test_rate_limit_beyond_budget_is_reported(self):
        with patch.object(config, "LLM_API_KEY", "key"), patch.object(config, "LLM_RATE_LIMIT_MAX_WAIT_SECONDS", 5), \
                patch.object(llm_researcher.requests, "post",
                             return_value=self.response(429, headers={"Retry-After": "60"})), \
                patch.object(llm_researcher.time, "sleep") as sleep:
            llm_researcher.last_failure = None
            self.assertIsNone(llm_researcher._llm_chat("system", "user"))
        self.assertEqual(llm_researcher.last_failure, "rate_limit")
        sleep.assert_not_called()


if __name__ == "__main__":
    unittest.main()
