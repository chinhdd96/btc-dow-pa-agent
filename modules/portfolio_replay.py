"""One-time replay of the portfolio over cached history, then hand-off to the live worker.

The replay drives the same Portfolio engine and the same research() as live on a
simulated clock. At each closed 15m bar: fill pending entries at the open, apply
funding, SL/TP/LIQ on the bar's high/low, bar-close exits, then new signals.
Whenever the live worker would research (genesis, or every N entries) research
runs with only the candles that had closed by then, so the LLM sees what it would
have seen live. State is checkpointed in the portfolio DB after every chunk and
LLM responses are cached on disk, so a restart resumes without repeating calls.
"""

from __future__ import annotations

import json
import logging
import time
from contextlib import contextmanager
from copy import deepcopy

import pandas as pd

import config
from modules import llm_researcher
from modules.paper_champion import entry_context, interval_td
from modules.portfolio_data import ms
from modules.portfolio_engine import Portfolio
from modules.portfolio_history import HistoricalMarketData, HistoryStore, first_open_ms
from modules.portfolio_research import ProposalError, prepared, research
from modules.portfolio_store import PortfolioStore
from modules.strategy_spec import compile_signal, diagnose_spec_entry, spec_id

logger = logging.getLogger(__name__)
MINUTE = 60_000
DAY = 86_400_000
CHUNK_BARS = 96 * 7
WARMUP_BARS = 1500
LISTING_BUFFER_DAYS = 30
HISTORY_EXTRA_DAYS = 75
RATE_LIMIT_PAUSE_SECONDS = 300
LLM_RETRY_BASE_SECONDS = 300
LLM_RETRY_MAX_SECONDS = 3600
PROGRESS_EVERY_DAYS = 30


def needs_replay(state: dict) -> bool:
    """Replay an empty portfolio, resume a running one; a finished replay that never got a
    Champion or an entry (e.g. the LLM was unavailable throughout) starts over."""
    if config.PORTFOLIO_REPLAY_DAYS <= 0:
        return False
    if (state.get("replay") or {}).get("status") == "running":
        return True
    idle = not any(m.get("position") or m.get("pending") for m in state["markets"].values())
    return state["entries"] == 0 and state["champion"] is None and idle


def _step_ms() -> int:
    return int(interval_td().total_seconds() * 1000)


def _stamp(value_ms: int) -> str:
    return pd.Timestamp(value_ms, unit="ms", tz="UTC").strftime("%Y-%m-%d %H:%M UTC")


def frames_at(frames: dict[str, pd.DataFrame], cursor_ms: int) -> dict[str, pd.DataFrame]:
    """Candles that had closed before cursor_ms, limited to the research lookback."""
    last_open = pd.Timestamp(cursor_ms - _step_ms(), unit="ms", tz="UTC")
    first_open = last_open - pd.Timedelta(days=config.HISTORY_DAYS)
    return {
        symbol: frame[(frame.open_time > first_open) & (frame.open_time <= last_open)].reset_index(drop=True)
        for symbol, frame in frames.items()
    }


def _records(frame: pd.DataFrame, spec: dict, first_ms: int, last_ms: int) -> dict[int, dict]:
    """Spec features for bars first_ms - 1 bar .. last_ms, warmed up like the live feed."""
    since = pd.Timestamp(first_ms - _step_ms(), unit="ms", tz="UTC")
    low = int(frame.open_time.searchsorted(since))
    high = int(frame.open_time.searchsorted(pd.Timestamp(last_ms, unit="ms", tz="UTC"), side="right"))
    window = prepared(frame.iloc[max(0, low - WARMUP_BARS):high].reset_index(drop=True), spec)
    window = window[window.open_time >= since]
    return {ms(stamp): row for stamp, row in zip(window.open_time, window.to_dict("records"))}


@contextmanager
def _replay_budgets():
    saved = config.RESEARCH_MAX_MINUTES, config.LLM_RATE_LIMIT_MAX_WAIT_SECONDS
    config.RESEARCH_MAX_MINUTES = config.PORTFOLIO_REPLAY_RESEARCH_MINUTES
    config.LLM_RATE_LIMIT_MAX_WAIT_SECONDS = config.PORTFOLIO_REPLAY_LLM_MAX_WAIT_SECONDS
    try:
        yield
    finally:
        config.RESEARCH_MAX_MINUTES, config.LLM_RATE_LIMIT_MAX_WAIT_SECONDS = saved


class Replay:
    def __init__(self, store: PortfolioStore, shutdown, notifier) -> None:
        self.store = store
        self.shutdown = shutdown
        self.notifier = notifier
        self.symbols = tuple(store.state["symbols"])
        self.history = HistoryStore(store.directory)
        self.step = _step_ms()
        self.frames: dict[str, pd.DataFrame] = {}

    # --- helpers ----------------------------------------------------------------

    def notify(self, message: str) -> None:
        logger.info("%s", message)
        try:
            self.notifier.send(message)
        except Exception:  # noqa: BLE001
            logger.warning("Replay Telegram message failed", exc_info=True)

    @property
    def meta(self) -> dict:
        return self.store.state["replay"]

    def save_meta(self, **changes) -> None:
        self.store.save({**self.store.state, "replay": {**self.meta, **changes}})

    def sync(self) -> None:
        days = config.PORTFOLIO_REPLAY_DAYS + config.HISTORY_DAYS + HISTORY_EXTRA_DAYS
        self.history.sync(self.symbols, int(time.time() * 1000) - days * DAY)
        feed = HistoricalMarketData(self.history)
        self.frames = {symbol: feed.frame(symbol) for symbol in self.symbols}

    def latest(self) -> int:
        """Open time of the newest bar every symbol has closed."""
        return min(ms(frame.open_time.iloc[-1]) for frame in self.frames.values())

    # --- lifecycle -----------------------------------------------------------------

    def start(self) -> None:
        self.notify(f"REPLAY: tải lịch sử {len(self.symbols)} cặp ({config.PORTFOLIO_REPLAY_DAYS} ngày) …")
        self.sync()
        state = self.store.state
        started = state["champion"] is not None or state["entries"] > 0
        if (state.get("replay") or {}).get("status") == "running" and started:
            self.notify(f"REPLAY tiếp tục từ {_stamp(self.meta['cursor_ms'])}")
            return
        # Nothing traded yet: (re)start from the beginning so no simulated time is lost.
        now = int(time.time() * 1000)
        youngest = max(first_open_ms(frame) for frame in self.frames.values())
        start = max(now - config.PORTFOLIO_REPLAY_DAYS * DAY, youngest + LISTING_BUFFER_DAYS * DAY)
        start = start // self.step * self.step
        state = deepcopy(self.store.state)
        # Evidence from a genesis attempt made "today" would leak the future into the replay.
        state.pop("last_genesis_attempt", None)
        state.pop("genesis_retry_at", None)
        state["replay"] = {
            "status": "running", "start_ms": start, "cursor_ms": start, "retry_at_ms": None,
            "created_utc": pd.Timestamp.now(tz="UTC").isoformat(),
        }
        self.store.save(state)
        self.notify(f"REPLAY bắt đầu từ {_stamp(start)} → hiện tại, sau đó chạy live")

    def run(self) -> None:
        self.start()
        backup_at = time.monotonic() + 3600
        progress_at = self.meta["cursor_ms"] + PROGRESS_EVERY_DAYS * DAY
        while not self.shutdown.is_set():
            cursor = self.meta["cursor_ms"]
            retry = self.meta.get("retry_at_ms") or 0
            if cursor > self.latest():
                self.sync()
                if cursor > self.latest():
                    self.finish()
                    return
                continue
            due = self.store.next_review()
            if due is not None and cursor >= retry:
                self.research(due, cursor)
                continue
            if self.store.state["champion"] is None:
                # Nothing can trade before a Champion exists: jump to the next genesis attempt.
                self.save_meta(cursor_ms=min(max(retry, cursor + self.step), self.latest() + self.step))
                continue
            stop = min(cursor + CHUNK_BARS * self.step, self.latest() + self.step)
            boundary = self.store.review_boundary()
            if due is not None:
                # A failed review waits for its retry time; keep trading on the current Champion.
                stop = min(stop, max(retry, cursor + self.step))
                boundary = float("inf")
            self.simulate(cursor, stop, boundary)
            cursor = self.meta["cursor_ms"]
            if cursor >= progress_at:
                progress_at = cursor + PROGRESS_EVERY_DAYS * DAY
                self.progress(cursor)
            if time.monotonic() >= backup_at:
                self.store.backup()
                backup_at = time.monotonic() + 3600

    def progress(self, cursor: int) -> None:
        state = self.store.state
        span = max(1, int(time.time() * 1000) - self.meta["start_ms"])
        done = 100 * (cursor - self.meta["start_ms"]) / span
        self.notify(
            f"REPLAY {_stamp(cursor)} | {done:.0f}% | Champion v{state['version']} | "
            f"Lượt vào {state['entries']} | Equity {Portfolio(state).equity():.2f} USDT"
        )

    def finish(self) -> None:
        cursor = self.meta["cursor_ms"]
        state = deepcopy(self.store.state)
        for market in state["markets"].values():
            market["last_candle"] = cursor - self.step
            if market.get("position") or market.get("pending"):
                market["last_minute"] = cursor - MINUTE
        state["replay"] = {**state["replay"], "status": "done",
                           "finished_utc": pd.Timestamp.now(tz="UTC").isoformat()}
        state.pop("genesis_retry_at", None)
        self.store.save(state)
        self.store.backup()
        closed = [json.loads(row[0]) for row in
                  self.store.db.execute("SELECT closed FROM entries WHERE closed IS NOT NULL")]
        wins = sum(trade["pnl"] > 0 for trade in closed)
        reviews = self.store.db.execute("SELECT COUNT(*) FROM reviews").fetchone()[0]
        self.notify(
            f"REPLAY XONG ({_stamp(self.meta['start_ms'])} → {_stamp(cursor)})\n"
            f"Champion v{state['version']} | Review {reviews} | Lượt vào {state['entries']} | "
            f"Đã đóng {len(closed)} (thắng {wins})\n"
            f"PnL đã chốt {sum(t['pnl'] for t in closed):+.2f} USDT | Equity {Portfolio(state).equity():.2f} USDT\n"
            "→ chuyển sang chạy live"
        )

    # --- research --------------------------------------------------------------------

    def research(self, due: int, cursor: int) -> None:
        context = self.store.review_context(due)
        view = frames_at(self.frames, cursor)
        retry_at = cursor + int(config.PORTFOLIO_REPLAY_RETRY_HOURS * 3600_000)
        failures = 0
        while not self.shutdown.is_set():
            llm_researcher.last_failure = None
            llm_researcher.cache_salt = f"retry{failures}" if failures else ""
            try:
                selected, report = research(deepcopy(self.store.state), context, frames=view, review=False)
                break
            except ProposalError:
                # The LLM is the problem, not this moment in history: wait in real time and ask
                # again at the same simulated time instead of skipping a day of the replay.
                failures += 1
                kind = llm_researcher.last_failure
                pause = RATE_LIMIT_PAUSE_SECONDS if kind == "rate_limit" else min(
                    LLM_RETRY_MAX_SECONDS, LLM_RETRY_BASE_SECONDS * 2 ** min(failures - 1, 4))
                detail = llm_researcher.last_failure_detail if kind else "JSON không đúng định dạng (thiếu variants)"
                logger.warning("Replay research at %s: LLM failure #%d (%s); retry in %ss",
                               _stamp(cursor), failures, detail, pause)
                if failures in (1, 3) or failures % 10 == 0:
                    self.notify(f"REPLAY {_stamp(cursor)}: AI lỗi lần {failures} — {kind or 'envelope'}: "
                                f"{detail[:300]}\nĐứng yên chờ {pause // 60} phút rồi thử lại")
                self.shutdown.wait(pause)
            except Exception:  # noqa: BLE001
                logger.exception("Replay research at %s failed; retrying in simulated time", _stamp(cursor))
                self.save_meta(retry_at_ms=retry_at)
                return
            finally:
                llm_researcher.cache_salt = ""
        else:
            return
        if failures:
            self.notify(f"REPLAY {_stamp(cursor)}: AI hoạt động lại sau {failures} lần lỗi")
        report["replay_time"] = _stamp(cursor)
        if report["decision"] == "DEFER":
            self.store.apply_research(due, None, report, defer={"replay": {**self.meta, "retry_at_ms": retry_at}})
            logger.info("Replay genesis deferred at %s: %s", _stamp(cursor), report["reason"])
            return
        state = self.store.apply_research(due, selected, report)
        self.save_meta(retry_at_ms=None)
        if report["decision"] == "PROMOTE":
            self.notify(f"REPLAY {_stamp(cursor)}: review #{due} PROMOTE → Champion v{state['version']} "
                        f"({report['reason']})")

    # --- bars --------------------------------------------------------------------------

    def simulate(self, cursor: int, stop: int, boundary: float) -> None:
        state = self.store.state
        champion = state["champion"]
        champion_id = spec_id(champion)
        last = stop - self.step
        specs = {champion_id: champion}
        for market in state["markets"].values():
            if pos := market.get("position"):
                specs.setdefault(spec_id(pos["spec"]), pos["spec"])
        rows = {sid: {symbol: _records(self.frames[symbol], spec, cursor, last) for symbol in self.symbols}
                for sid, spec in specs.items()}
        signals = {sid: compile_signal(spec) for sid, spec in specs.items()}
        engine = Portfolio(deepcopy(state))
        end = cursor
        for bar in range(cursor, stop, self.step):
            current = {symbol: rows[champion_id][symbol].get(bar) for symbol in self.symbols}
            for symbol, row in current.items():
                if row:
                    engine.state["markets"][symbol]["mark"] = row["open"]
            for symbol, row in current.items():
                if row:
                    engine.fill(symbol, bar, row["open"])
            for symbol, row in current.items():
                if row:
                    self._bar(engine, symbol, bar, row, rows, signals, champion, champion_id)
            end = bar + self.step
            if engine.state["entries"] >= boundary:
                break
        engine.state["replay"] = {**engine.state["replay"], "cursor_ms": end}
        self.store.save(engine.state, engine.opened, engine.closed)

    def _bar(self, engine, symbol, bar, row, rows, signals, champion, champion_id) -> None:
        market = engine.state["markets"][symbol]
        previous = rows[champion_id][symbol].get(bar - self.step)
        rate = row.get("funding_event_rate")
        if rate is not None:
            engine.funding(symbol, bar, rate)
        engine.touch(symbol, bar, row["high"], row["low"], row["close"])
        side = signals[champion_id](row, previous) if previous else None
        opposite, exit_atr = side, row["atr"]
        if (pos := market.get("position")) and (position_id := spec_id(pos["spec"])) != champion_id:
            old_row = rows[position_id][symbol].get(bar)
            old_previous = rows[position_id][symbol].get(bar - self.step)
            opposite = signals[position_id](old_row, old_previous) if old_row and old_previous else None
            exit_atr = old_row["atr"] if old_row else exit_atr
        engine.close_bar(symbol, bar + self.step, row["high"], row["low"], row["close"], exit_atr, opposite)
        market["last_candle"] = bar
        context = entry_context(pd.Series(row), champion) if side is not None else None
        engine.signal(symbol, side=side, atr=row["atr"], spec=champion,
                      signal_time=bar, fill_time=bar + self.step, context=context)
        if previous and not market.get("position") and not market.get("pending"):
            why = diagnose_spec_entry(row, previous, champion)["why"].splitlines()[0]
            ticks = market.setdefault("ticks", {})
            ticks[why] = ticks.get(why, 0) + 1


def run_replay(store: PortfolioStore, shutdown, notifier) -> None:
    llm_researcher.set_response_cache(store.directory / "llm_cache.sqlite3")
    try:
        with _replay_budgets():
            Replay(store, shutdown, notifier).run()
    finally:
        llm_researcher.set_response_cache(None)
