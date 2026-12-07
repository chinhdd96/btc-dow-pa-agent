"""Persistent Futures history for the portfolio replay.

Candles and funding are kept as gzip CSV under PORTFOLIO_DATA_DIR/history, so a
restart only downloads what is new. Requests are paced to stay well inside the
Binance IP weight limit (a 1500-candle klines page weighs 10 of 2400 per minute).
"""

from __future__ import annotations

import logging
import time
from pathlib import Path

import pandas as pd

import config
from modules import quant_data
from modules.paper_champion import interval_td
from modules.portfolio_data import MarketData, ms

logger = logging.getLogger(__name__)
PAGE_PAUSE_SECONDS = 0.35
_KLINE_COLUMNS = ("open_time", "open", "high", "low", "close", "volume", "quote_volume", "taker_buy_quote")


def intervals() -> list[str]:
    """Main entry timeframe plus the higher timeframes used for bias columns."""
    return [config.TIMEFRAME_MAIN] + [item[0] for item in quant_data._htf_enrich_stack()]


def _get_patient(path: str, params: dict, attempts: int = 8):
    for attempt in range(attempts):
        try:
            return quant_data._get(path, params)
        except RuntimeError as exc:
            cooldown = quant_data._rate_limited_until - time.monotonic()
            wait = max(cooldown, 5.0 * (attempt + 1))
            logger.warning("Binance %s failed (%s); retrying in %.0fs", path, exc, wait)
            time.sleep(wait)
    raise RuntimeError(f"Binance {path} failed after {attempts} attempts")


def _pages(path: str, params: dict, start_ms: int, end_ms: int, stamp, limit: int) -> list:
    rows: list = []
    cursor = start_ms
    while cursor < end_ms:
        batch = _get_patient(path, {**params, "startTime": cursor, "endTime": end_ms, "limit": limit})
        if not batch:
            break
        rows.extend(batch)
        following = stamp(batch[-1]) + 1
        if following <= cursor or len(batch) < limit:
            break
        cursor = following
        time.sleep(PAGE_PAUSE_SECONDS)
    return rows


class HistoryStore:
    def __init__(self, directory: Path) -> None:
        self.directory = directory / "history"
        self.directory.mkdir(parents=True, exist_ok=True)

    def _path(self, symbol: str, name: str) -> Path:
        return self.directory / f"{symbol}_{name}.csv.gz"

    def _read(self, symbol: str, name: str) -> pd.DataFrame | None:
        path = self._path(symbol, name)
        return pd.read_csv(path) if path.exists() else None

    def _write(self, symbol: str, name: str, frame: pd.DataFrame) -> None:
        path = self._path(symbol, name)
        temporary = path.with_suffix(".tmp")
        frame.to_csv(temporary, index=False, compression="gzip")
        temporary.replace(path)

    def sync(self, symbols, start_ms: int, end_ms: int | None = None) -> None:
        """Download candles and funding from start_ms (or the cached end) to now."""
        end_ms = end_ms or int(time.time() * 1000)
        for symbol in symbols:
            for interval in intervals():
                self._sync_klines(symbol, interval, start_ms, end_ms)
            self._sync_funding(symbol, start_ms, end_ms)

    def _sync_klines(self, symbol: str, interval: str, start_ms: int, end_ms: int) -> None:
        old = self._read(symbol, interval)
        step = int(interval_td(interval).total_seconds() * 1000)
        begin = int(old.open_time.iloc[-1]) + step if old is not None and not old.empty else start_ms
        rows = _pages("/fapi/v1/klines", {"symbol": symbol, "interval": interval},
                      begin, end_ms, lambda row: int(row[0]), 1500)
        new = pd.DataFrame(
            [(int(r[0]), *(float(r[i]) for i in (1, 2, 3, 4, 5, 7, 10))) for r in rows if int(r[6]) < end_ms],
            columns=_KLINE_COLUMNS,
        )
        if new.empty:
            return
        merged = pd.concat([old, new]) if old is not None else new
        merged = merged.drop_duplicates("open_time").sort_values("open_time")
        self._write(symbol, interval, merged)
        logger.info("History %s %s: +%d candles (total %d)", symbol, interval, len(new), len(merged))

    def _sync_funding(self, symbol: str, start_ms: int, end_ms: int) -> None:
        old = self._read(symbol, "funding")
        begin = int(old.funding_time.iloc[-1]) + 1 if old is not None and not old.empty else start_ms
        rows = _pages("/fapi/v1/fundingRate", {"symbol": symbol}, begin, end_ms,
                      lambda row: int(row["fundingTime"]), 1000)
        new = pd.DataFrame(
            [(int(r["fundingTime"]), float(r["fundingRate"])) for r in rows],
            columns=("funding_time", "funding_event_rate"),
        )
        if new.empty:
            return
        merged = pd.concat([old, new]) if old is not None else new
        self._write(symbol, "funding", merged.drop_duplicates("funding_time").sort_values("funding_time"))

    def candles(self, symbol: str, interval: str) -> pd.DataFrame:
        raw = self._read(symbol, interval)
        if raw is None or raw.empty:
            raise RuntimeError(f"No cached history for {symbol} {interval}")
        raw["open_time"] = pd.to_datetime(raw.open_time, unit="ms", utc=True)
        if interval != config.TIMEFRAME_MAIN:
            return raw.reset_index(drop=True)
        # Exchange maintenance can leave holes; research needs a contiguous grid.
        grid = pd.date_range(raw.open_time.iloc[0], raw.open_time.iloc[-1], freq=interval_td(interval))
        full = raw.set_index("open_time").reindex(grid)
        missing = full.close.isna()
        if missing.any():
            logger.info("History %s %s: filled %d missing candles", symbol, interval, int(missing.sum()))
            close = full.close.ffill()
            for column in ("open", "high", "low", "close"):
                full[column] = full[column].fillna(close)
            for column in ("volume", "quote_volume", "taker_buy_quote"):
                full[column] = full[column].fillna(0.0)
        return full.rename_axis("open_time").reset_index()

    def funding(self, symbol: str) -> pd.DataFrame:
        raw = self._read(symbol, "funding")
        if raw is None or raw.empty:
            return pd.DataFrame(columns=["funding_time", "funding_event_rate"])
        raw["funding_time"] = pd.to_datetime(raw.funding_time, unit="ms", utc=True)
        return raw


class HistoricalMarketData(MarketData):
    """MarketData that reads the cached history instead of calling Binance."""

    def __init__(self, history: HistoryStore) -> None:
        super().__init__(days=0)
        self.history = history

    def candles(self, interval: str, days: int, symbol: str) -> pd.DataFrame:
        key = (symbol, interval)
        if key not in self.raw:
            self.raw[key] = self.history.candles(symbol, interval)
        return self.raw[key]

    def funding_history(self, symbol: str, days: int) -> pd.DataFrame:
        return self.history.funding(symbol)

    def open_interest(self, symbol: str) -> pd.DataFrame:
        # Binance keeps only ~21 days of OI history, so it is unknown for the replay.
        return pd.DataFrame(columns=["open_time", "oi_change"])


def first_open_ms(frame: pd.DataFrame) -> int:
    return ms(frame.open_time.iloc[0])
