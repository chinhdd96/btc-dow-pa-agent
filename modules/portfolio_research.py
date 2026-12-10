"""One portfolio research job, with a chronological holdout for promotion."""

from __future__ import annotations

import json
import logging
import time
from collections import Counter

import numpy as np
import pandas as pd

import config
from modules.features_catalog import ensure_features_for_spec
from modules.indicator_catalog import catalog_for_prompt
from modules.llm_researcher import _SPEC_EXAMPLE, _llm_chat
from modules.paper_champion import interval_td
from modules.portfolio_data import MarketData, ms
from modules.portfolio_engine import Portfolio, new_state
from modules.spec_backtest import _score, metrics_from_trades
from modules.spec_evolution import cap_leverage
from modules.strategy_spec import (
    apply_ops, compile_signal, family_shape_ok, normalize_spec, short_conditions, spec_id,
)

logger = logging.getLogger(__name__)
PROMPT_VERSION = "portfolio-v3"
# Two proposal attempts with a 45 s timeout each, plus margin
_LLM_ROUND_SECONDS = 120
_FEEDBACK_ROWS = 6


class ProposalError(RuntimeError):
    """The LLM produced no usable candidate envelope (transport failure or wrong shape)."""


def _qualified(metrics: dict, minimum_trades: int) -> bool:
    return (
        metrics["trade_count"] >= minimum_trades and metrics["net_return_pct"] > 0
        and metrics["profit_factor"] > 1.05
    )


def _trade_costs(trade: dict) -> float:
    """Fees plus the slippage already embedded in both fill prices."""
    slippage = config.SLIPPAGE_RATE * trade["qty"] * (trade["entry"] + trade["exit"])
    return trade["entry_fee"] + trade["exit_fee"] + slippage


def _cost_model() -> dict:
    return {
        "fee_rate_per_side": config.FEE_RATE,
        "slippage_rate_per_side": config.SLIPPAGE_RATE,
        "round_trip_pct_of_notional": round(200 * (config.FEE_RATE + config.SLIPPAGE_RATE), 4),
        "margin_fraction_per_entry": config.MAX_MARGIN_FRACTION,
        "note": (
            "Every entry pays the round trip on notional (margin x leverage). Frequent small-target "
            "trades on this timeframe lose to costs; prefer fewer entries whose target is several "
            "times the round-trip cost (higher reward_r, wider atr_stop, trend/HTF filters)."
        ),
    }


def _validation_row(candidate: dict, folds: list[dict], days: float) -> dict:
    spec = candidate["spec"]
    trades = sum(fold["trade_count"] for fold in folds)
    row = {
        **candidate, "id": spec_id(spec), "conditions": short_conditions(spec, max_len=200),
        "folds": folds, "score": sum(fold["score"] for fold in folds) / len(folds),
        "positive_folds": sum(fold["net_return_pct"] > 0 for fold in folds),
        "trades": trades, "trades_per_day": round(trades / days, 2) if days > 0 else None,
        "gross_pnl": round(sum(fold["gross_pnl"] for fold in folds), 2),
        "costs": round(sum(fold["costs"] for fold in folds), 2),
        "net_pnl": round(sum(fold["net_pnl"] for fold in folds), 2),
    }
    verdict = []
    if trades < config.MIN_VALIDATION_TRADES:
        verdict.append("too_few_trades")
    if row["gross_pnl"] <= 0:
        verdict.append("no_edge_before_costs")
    elif row["net_pnl"] <= 0:
        verdict.append("costs_exceed_edge")
    if row["positive_folds"] < min(config.WF_MIN_POSITIVE_FOLDS, len(folds)):
        verdict.append("unstable_across_folds")
    row["verdict"] = verdict or ["qualified"]
    return row


def _feedback(row: dict) -> dict:
    keys = ("id", "source", "conditions", "trades", "trades_per_day", "gross_pnl", "costs",
            "net_pnl", "positive_folds", "score", "verdict")
    item = {key: row.get(key) for key in keys}
    if row.get("hypothesis"):
        item["hypothesis"] = row["hypothesis"][:200]
    return item


def prepared(frame: pd.DataFrame, spec: dict) -> pd.DataFrame:
    return ensure_features_for_spec(frame, spec).set_index("open_time", drop=False)


def simulate(frames: dict[str, pd.DataFrame], spec: dict, times: pd.DatetimeIndex, deadline: float) -> dict:
    symbols = tuple(frames)
    fn = compile_signal(spec)
    engine = Portfolio(new_state(symbols, config.INITIAL_CAPITAL))
    engine.state["version"] = 1
    start = times[0]
    duration = interval_td()
    end = times[-1]
    duration_ms = int(duration.total_seconds() * 1000)
    data = {}
    prior = {}
    for symbol, frame in frames.items():
        relevant = frame.loc[start - duration : end]
        expected = pd.DatetimeIndex([start - duration]).append(times)
        if not relevant.index.equals(expected):
            raise ValueError(f"Unaligned or incomplete research window for {symbol}")
        records = iter(relevant.to_dict("records"))
        prior[symbol] = next(records)
        data[symbol] = records
    peak, drawdown = config.INITIAL_CAPITAL, 0.0
    for index, stamp in enumerate(times):
        if index % 256 == 0 and time.monotonic() >= deadline:
            raise TimeoutError("Portfolio backtest reached its time budget")
        now = ms(stamp)
        rows = {symbol: next(data[symbol]) for symbol in symbols}
        for symbol, row in rows.items():
            engine.state["markets"][symbol]["mark"] = row["open"]
        for symbol, row in rows.items():
            engine.fill(symbol, now, row["open"])
        for symbol, row in rows.items():
            rate = row.get("funding_event_rate")
            if rate is not None:
                engine.funding(symbol, now, rate)
            engine.touch(symbol, now, row["high"], row["low"], row["close"])
            signal = fn(row, prior[symbol])
            engine.close_bar(symbol, now + duration_ms, row["high"], row["low"], row["close"], row["atr"], signal)
            engine.signal(symbol, side=signal, atr=row["atr"], spec=spec,
                          signal_time=now, fill_time=now + duration_ms)
        prior = rows
        equity = engine.equity()
        peak = max(peak, equity)
        drawdown = max(drawdown, (peak - equity) / peak)
    for symbol, market in engine.state["markets"].items():
        if market.get("position"):
            engine.close(symbol, ms(end) + duration_ms, "END", market["mark"])
    totals = metrics_from_trades(engine.closed)
    net = sum(trade["pnl"] for trade in engine.closed)
    costs = sum(_trade_costs(trade) for trade in engine.closed)
    result = {**totals, "max_drawdown_pct": 100 * drawdown,
              "net_pnl": net, "costs": costs, "gross_pnl": net + costs}
    if engine.closed:
        result["score"] = _score(result["net_return_pct"], drawdown, result["profit_factor"], len(engine.closed))
    by_symbol = {symbol: {"trades": 0, "pnl": 0.0} for symbol in symbols}
    for trade in engine.closed:
        item = by_symbol[trade["symbol"]]
        item["trades"] += 1
        item["pnl"] += trade["pnl"]
    result["symbols"] = by_symbol
    return result


def _propose(symbols: tuple[str, ...], context: dict, current: dict | None, summary: dict) -> list[dict]:
    count = config.FAMILY_VARIANTS if current else config.FAMILY_GENESIS_DRAFTS
    prompt = {
        "task": (
            "Propose one shared indicator strategy for all portfolio symbols, with one shared wallet. "
            "Evaluate mechanisms across symbols and regimes and avoid relying on one coin. "
            "Reference supplied evidence IDs. Open entries are censored outcomes. "
            "Genesis supplies complete Specs even when there are no paper trades. "
            "Provide distinct entry mechanisms. "
            "Candidates are judged after fees and slippage (see costs). "
            "portfolio.this_run_failed_candidates and portfolio.previous_genesis_validation list candidates "
            "that already failed validation, with gross_pnl, costs, net_pnl and verdict. Do not resubmit them "
            "or near-copies; fix the failure: costs_exceed_edge -> fewer, larger trades (higher reward_r, "
            "wider atr_stop, stricter trigger, trend or HTF filter); no_edge_before_costs -> a different "
            "mechanism; too_few_trades -> a trigger that fires more often; unstable_across_folds -> a regime filter. "
            "The example Spec shows the exact condition format. Use only IDs from allowed_evidence_refs. "
            "Review supplies alternative patches of one or two ops. "
            "If review evidence is insufficient, return insufficient_evidence and no variants."
        ),
        "max_candidates": min(count, 2),
        "symbols": symbols, "timeframe": config.TIMEFRAME_MAIN, "market": summary,
        "portfolio": context, "current_spec": current, "costs": _cost_model(),
        "catalog": catalog_for_prompt(),
        "allowed_evidence_refs": [
            *(f"market:{symbol}" for symbol in symbols),
            *(f"entry:{entry['entry_seq']}" for entry in context["entries"]),
        ],
        "constraints": {
            "distinct_indicators": [config.FAMILY_MIN_INDICATORS, config.FAMILY_MAX_INDICATORS],
            "patch_actions": ["add", "remove", "replace", "tune", "exit", "mtf"],
            "condition_blocks": ["entry_long", "entry_short", "filters"],
            "leverage": [x for x in config.LEVERAGE_CANDIDATES if x <= config.FAMILY_MAX_LEVERAGE],
        },
        "output": {
            "insufficient_evidence": False,
            "variants": [{
                "hypothesis": "string", "evidence_refs": [f"market:{symbols[0]}"],
                "expected_effect": "measurable outcome",
                **({"ops": [{"action": "tune", "target": "filters", "index": 0, "value": 20}]}
                   if current else {"spec": _SPEC_EXAMPLE}),
            }],
        },
    }
    system = "You propose paper research candidates. Return one compact JSON object without Markdown."
    for attempt in range(2):
        if attempt:
            prompt["max_candidates"] = 1
            prompt["repair"] = "Return exactly one complete variant in the shown JSON shape when sufficient. Keep text short."
        response = _llm_chat(system, json.dumps(prompt, separators=(",", ":")),
                             temperature=0.2 if attempt else 0.35, timeout=45,
                             max_tokens=config.LLM_MAX_COMPLETION_TOKENS * (2 if attempt else 1))
        if (isinstance(response, dict) and isinstance(response.get("variants"), list)
                and isinstance(response.get("insufficient_evidence", False), bool)
                and (current is not None or response["variants"])):
            break
        logger.warning("Portfolio proposal attempt %d returned no usable response envelope (%s)", attempt + 1,
                       "valid JSON without variants" if isinstance(response, dict) else "no response")
    else:
        raise ProposalError("Portfolio LLM proposal failed after two attempts; see LLM diagnostic logs")
    if current and response.get("insufficient_evidence", False):
        logger.info("Portfolio proposal: insufficient review evidence")
        return []
    found = {}
    rejected = Counter()
    evidence = set(prompt["allowed_evidence_refs"])
    for item in response["variants"][:count]:
        if not isinstance(item, dict):
            rejected["not_object"] += 1
            continue
        refs = item.get("evidence_refs")
        refs = [ref for ref in refs if isinstance(ref, str) and ref in evidence] if isinstance(refs, list) else []
        if current and not refs:
            rejected["missing_evidence"] += 1
            continue
        annotations = {key: item[key].strip() for key in ("hypothesis", "expected_effect")
                       if isinstance(item.get(key), str) and item[key].strip()}
        if current and len(annotations) != 2:
            rejected["missing_annotations"] += 1
            continue
        try:
            ops = item.get("ops")
            candidate = (apply_ops(current, ops) if isinstance(ops, list) and 1 <= len(ops) <= 2 else None
                         ) if current else normalize_spec(item["spec"])
            valid, problem = family_shape_ok(candidate) if candidate else (False, "invalid_patch")
            if valid:
                candidate = cap_leverage(candidate)
                found[spec_id(candidate)] = {
                    "spec": candidate, "hypothesis": annotations.get("hypothesis", "")[:400],
                    "evidence_refs": refs, "expected_effect": annotations.get("expected_effect", "")[:200],
                }
            else:
                rejected[problem.split(":", 1)[0]] += 1
        except (KeyError, TypeError, AttributeError, ValueError):
            rejected["malformed_spec"] += 1
    logger.info("Portfolio proposals: received=%d valid=%d rejected=%s",
                len(response["variants"]), len(found), dict(rejected))
    return list(found.values())


def _review(report: dict) -> dict:
    payload = {
        "instructions": (
            "Audit the portfolio decision using the supplied metrics and evidence IDs. "
            "Identify thin samples, PnL concentration, and disagreement between historical and paper results. "
            "Do not infer outcomes from open entries or pick orders. Suggest at most three testable hypotheses. "
            "Return JSON with summary, insufficient_evidence, and findings and next_hypotheses arrays. "
            "Each array item has text and evidence_refs. Use only IDs in evidence."
        ),
        "evidence": report["evidence"],
        "decision": report["decision"],
    }
    response = _llm_chat("You are a portfolio research reviewer. Return one JSON object.",
                         json.dumps(payload), temperature=0.2, timeout=45)
    if (not isinstance(response, dict) or not isinstance(response.get("summary"), str)
            or not isinstance(response.get("insufficient_evidence"), bool)):
        logger.warning("Portfolio LLM review unavailable or invalid; keeping the Python evaluation decision")
        return {
            "status": "unavailable", "summary": "", "insufficient_evidence": None,
            "findings": [], "next_hypotheses": [],
        }
    checked = {}
    for key in ("findings", "next_hypotheses"):
        checked[key] = []
        items = response.get(key)
        for item in (items if isinstance(items, list) else [])[:3]:
            if not isinstance(item, dict) or not isinstance(item.get("text"), str):
                continue
            refs = item.get("evidence_refs")
            if isinstance(refs, list) and refs and all(isinstance(x, str) and x in report["evidence"] for x in refs):
                checked[key].append({"text": item["text"][:500], "evidence_refs": refs})
    return {
        "status": "completed",
        "summary": str(response.get("summary") or "")[:800],
        "insufficient_evidence": response.get("insufficient_evidence") is True,
        **checked,
    }


def _genesis_baselines() -> list[dict]:
    def condition(ind, op, value, **params):
        return {"ind": ind, "op": op, "value": value, "params": params}

    profiles = (
        _SPEC_EXAMPLE,
        {
            "name": "range_reversion",
            "entry_long": [condition("bb_z", "cross_up", -1.5, period=20, std=2.0),
                           condition("rsi", "lt", 50, period=14)],
            "entry_short": [condition("bb_z", "cross_down", 1.5, period=20, std=2.0),
                            condition("rsi", "gt", 50, period=14)],
            "filters": [condition("adx", "lt", 23, period=14)],
            "exit": {"atr_stop": 1.5, "reward_r": 1.5, "leverage": 2, "max_bars": 24},
        },
        {
            "name": "momentum_breakout",
            "entry_long": [condition("ret", "cross_up", 0.006, period=10),
                           condition("dist_to_ema", "gt", 0, period=50)],
            "entry_short": [condition("ret", "cross_down", -0.006, period=10),
                            condition("dist_to_ema", "lt", 0, period=50)],
            "filters": [condition("vol_ratio", "gt", 1.15, period=20)],
            "exit": {"atr_stop": 2, "reward_r": 2, "leverage": 2, "max_bars": 32},
        },
    )
    return [{"spec": cap_leverage(spec), "source": "catalog_baseline"}
            for spec in profiles if family_shape_ok(spec)[0]]


def research(
    state: dict, context: dict, *, frames: dict[str, pd.DataFrame] | None = None, review: bool = True,
) -> tuple[dict | None, dict]:
    """frames: closed candles known at decision time (the replay passes a slice per moment)."""
    symbols = tuple(state["symbols"])
    current = state["champion"]
    if frames is None:
        feed = MarketData(config.HISTORY_DAYS)
        frames = {symbol: feed.frame(symbol) for symbol in symbols}
    start = max(frame.open_time.iloc[0] for frame in frames.values())
    latest = min(frame.open_time.iloc[-1] for frame in frames.values())
    proposal_context = context
    if current is None and (prior := state.get("last_genesis_attempt")):
        rows = prior.get("evidence", {}).get("validation", [])
        rows = sorted(rows, key=lambda row: row.get("score", -999), reverse=True)
        proposal_context = {
            **context,
            "previous_genesis_validation": [_feedback(row) for row in rows[:_FEEDBACK_ROWS]],
        }
    if context["entries"]:
        first_entry = min(item["entry_time"] for item in context["entries"])
        before_paper = pd.Timestamp(first_entry, unit="ms", tz="UTC") - 2 * interval_td()
        if before_paper - start >= 800 * interval_td():
            latest = min(latest, before_paper)
        else:
            # A sparse batch can span the whole historical sample. Keep its outcomes
            # out of proposal generation when there is no disjoint evaluation window.
            proposal_context = {**context, "entries": [], "closed_count": 0, "previous_hypotheses": []}
    times = pd.date_range(start, latest, freq=interval_td())
    if len(times) < 800:
        raise ValueError("Portfolio research requires at least 800 aligned candles")
    middle = int(len(times) * config.TRAIN_FRACTION)
    split = (middle + len(times)) // 2
    validation = times[middle:split]
    holdout = times[split:]
    if len(validation) < 2 or holdout.empty:
        raise ValueError("Portfolio research windows are empty")
    summary = {
        symbol: {
            "bars": len(frame.loc[frame.open_time < holdout[0]]),
            "last_validation_close": float(frame.loc[frame.open_time < holdout[0], "close"].iloc[-1]),
        }
        for symbol, frame in frames.items()
    }
    deadline = time.monotonic() + config.RESEARCH_MAX_MINUTES * 60
    validation_deadline = time.monotonic() + config.RESEARCH_MAX_MINUTES * 60 * 0.7
    validation_days = len(validation) * interval_td() / pd.Timedelta(days=1)
    windows = np.array_split(np.arange(len(validation)), min(config.WF_FOLDS, len(validation)))
    seeds = [{"spec": current}] if current else _genesis_baselines()
    ranked: list[dict] = []
    seen: set[str] = set()
    rounds = 0
    timed_out = False
    finalist = current_row = None
    for round_no in range(1, max(1, config.FAMILY_FEEDBACK_ROUNDS) + 1):
        if round_no > 1 and time.monotonic() + _LLM_ROUND_SECONDS >= validation_deadline:
            break
        failed = sorted((row for row in ranked if row["verdict"] != ["qualified"]),
                        key=lambda row: row["score"], reverse=True)
        round_context = ({**proposal_context, "this_run_failed_candidates": [_feedback(row) for row in failed[:_FEEDBACK_ROWS]]}
                         if failed else proposal_context)
        try:
            proposals = _propose(symbols, round_context, current, summary)
        except RuntimeError:
            if round_no == 1:
                raise
            logger.warning("Portfolio feedback round %d: LLM proposal failed, keeping earlier candidates", round_no)
            break
        rounds = round_no
        fresh = []
        for candidate in seeds + proposals:
            candidate_id = spec_id(candidate["spec"])
            if candidate_id not in seen:
                seen.add(candidate_id)
                fresh.append(candidate)
        seeds = []
        if not fresh and round_no > 1:
            break
        for candidate in fresh:
            if ranked and time.monotonic() >= validation_deadline:
                timed_out = True
                break
            spec = candidate["spec"]
            try:
                data = {symbol: prepared(frame, spec) for symbol, frame in frames.items()}
                folds = [simulate(data, spec, validation[indices], validation_deadline) for indices in windows]
            except TimeoutError:
                if not ranked:
                    raise
                timed_out = True
                break
            ranked.append(_validation_row(candidate, folds, validation_days))
        current_row = ranked[0] if current else None
        qualified = [row for row in ranked if row["verdict"] == ["qualified"]]
        finalist = max(qualified, key=lambda row: row["score"], default=None)
        improved = finalist is not None and (not current_row or finalist["score"] > current_row["score"])
        logger.info("Portfolio feedback round %d: candidates=%d qualified=%d improved=%s",
                    round_no, len(fresh), len(qualified), improved)
        if improved or timed_out:
            break
    selected = None
    reason = "no_validation_qualified" if finalist is None else "no_validation_improvement"
    evidence = {
        "batch": context,
        "validation": [{key: value for key, value in row.items() if key != "spec"} for row in ranked],
    }
    evidence.update({f"entry:{item['entry_seq']}": item for item in context["entries"]})
    for symbol in symbols:
        trades = [item for item in context["entries"] if item["symbol"] == symbol]
        closed = [item for item in trades if item["status"] == "closed"]
        evidence[f"market:{symbol}"] = {
            **summary[symbol], "entries": len(trades), "closed": len(closed),
            "realized_pnl": sum(item["pnl"] for item in closed),
            "ticks": context["markets"].get(symbol, {}),
        }
    if finalist and (not current_row or finalist["score"] > current_row["score"]):
        spec = finalist["spec"]
        challenger = simulate({s: prepared(f, spec) for s, f in frames.items()}, spec, holdout, deadline)
        evidence["holdout:challenger"] = challenger
        logger.info("Portfolio holdout spec=%s trades=%d (min=%d) return=%+.3f%% (min > 0) PF=%.3f (min > 1.05) "
                    "gross=%+.2f costs=%.2f",
                    finalist["id"], challenger["trade_count"], config.MIN_TEST_TRADES,
                    challenger["net_return_pct"], challenger["profit_factor"],
                    challenger["gross_pnl"], challenger["costs"])
        incumbent = None
        if current:
            incumbent = simulate({s: prepared(f, current) for s, f in frames.items()}, current, holdout, deadline)
            evidence["holdout:champion"] = incumbent
        if _qualified(challenger, config.MIN_TEST_TRADES) and (not incumbent or challenger["score"] > incumbent["score"]):
            selected = spec
            reason = "qualified_holdout"
        else:
            reason = "holdout_gate_failed"
    report = {
        "end_entry": context["end_entry"], "prompt_version": PROMPT_VERSION, "model": config.LLM_MODEL,
        "decision": "PROMOTE" if selected else ("KEEP" if current else "DEFER"), "reason": reason,
        "candidate_id": spec_id(selected) if selected else None, "evidence": evidence, "rounds": rounds,
        "validation_window": [str(validation[0]), str(validation[-1])],
        "holdout_window": [str(holdout[0]), str(holdout[-1])],
    }
    logger.info("Portfolio evaluation entry=%d decision=%s reason=%s",
                report["end_entry"], report["decision"], reason)
    if not selected and not current:
        return None, report
    report["review"] = _review(report) if review else {
        "status": "skipped", "summary": "", "insufficient_evidence": None,
        "findings": [], "next_hypotheses": [],
    }
    return selected, report
