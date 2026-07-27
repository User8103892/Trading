"""
Layer 2 -- Backtest engine, walk-forward validation, and the six-filter
survival funnel for the strategy testing system.

Builds on Layer 1 (data + strategy library). Can be imported by later layers
(param sensitivity, bootstrap stress tests, reporting), and can also be run
directly as a script:

    python layer2_backtest_engine.py

Running it will:
  1. Download data and build the config grid via Layer 1.
  2. Run every (config x asset) backtest through 5-window walk-forward
     validation.
  3. Write every result to sweep_results.csv (with filter flags included).
  4. Print the six-filter survival funnel report.
  5. Write survivors.csv (the subset that passed all six filters).
"""

from __future__ import annotations

import json
import warnings
from dataclasses import dataclass, fields
from typing import Callable

import numpy as np
import pandas as pd

import layer1_data_and_strategies as L1

warnings.filterwarnings("ignore")

# ===========================================================================
# 1. RETURNS, COSTS, METRICS
# ===========================================================================

DEFAULT_COST_BPS = 1.0
# crypto trades wider spreads / higher effective slippage than listed equities & ETFs
DEFAULT_COST_OVERRIDES_BPS = {"BTC-USD": 10.0, "ETH-USD": 10.0}

TRADING_DAYS_PER_YEAR = 252


def asset_returns(df: pd.DataFrame) -> pd.Series:
    """Daily close-to-close return series."""
    return df["Close"].pct_change().fillna(0.0)


def cost_bps_for(asset: str, cost_bps: float = DEFAULT_COST_BPS, overrides: dict | None = None) -> float:
    overrides = overrides if overrides is not None else DEFAULT_COST_OVERRIDES_BPS
    return overrides.get(asset, cost_bps)


def strategy_returns(df: pd.DataFrame, positions: pd.Series, cost_bps: float = DEFAULT_COST_BPS) -> pd.Series:
    """
    Daily strategy return = position x next-day asset return, minus a per-side
    transaction cost charged on every position change.

    `positions` comes from Layer 1 and already embeds the one-bar no-look-ahead
    shift (today's position was decided using data through yesterday's close).
    Multiplying it by the same-indexed asset return therefore correctly means
    "the return earned on the day after the signal was formed" -- i.e. the
    next-day return relative to the information the position was built on.
    """
    ret = asset_returns(df)
    cost = (cost_bps / 1e4) * positions.diff().abs().fillna(0.0)
    return positions * ret - cost


def sharpe_ratio(returns: pd.Series, periods_per_year: int = TRADING_DAYS_PER_YEAR) -> float:
    if len(returns) < 2:
        return 0.0
    sd = returns.std()
    if sd == 0 or np.isnan(sd):
        return 0.0
    return float(returns.mean() / sd * np.sqrt(periods_per_year))


def max_drawdown(returns: pd.Series) -> float:
    if len(returns) == 0:
        return 0.0
    equity = (1.0 + returns).cumprod()
    peak = equity.cummax()
    dd = equity / peak - 1.0
    return float(dd.min())


def trade_count(positions: pd.Series) -> int:
    return int((positions != positions.shift(1)).fillna(False).sum())


def compute_metrics(returns: pd.Series, positions: pd.Series, periods_per_year: int = TRADING_DAYS_PER_YEAR) -> dict:
    """The three core metrics for any (returns, positions) pair."""
    return {
        "sharpe": sharpe_ratio(returns, periods_per_year),
        "max_drawdown": max_drawdown(returns),
        "trades": trade_count(positions),
    }


# ===========================================================================
# 2. WALK-FORWARD VALIDATION
# ===========================================================================

def walk_forward_masks(n: int, n_windows: int = 5, is_frac: float = 0.7) -> tuple[np.ndarray, np.ndarray]:
    """
    Split the first `n` integer positions into `n_windows` sequential, roughly
    equal windows. Within each window the first `is_frac` is in-sample and the
    remainder is out-of-sample. Returns (is_mask, oos_mask) boolean arrays.
    """
    is_mask = np.zeros(n, dtype=bool)
    oos_mask = np.zeros(n, dtype=bool)
    for window in np.array_split(np.arange(n), n_windows):
        if len(window) == 0:
            continue
        split = int(len(window) * is_frac)
        is_mask[window[:split]] = True
        oos_mask[window[split:]] = True
    return is_mask, oos_mask


def walk_forward_metrics(
    df: pd.DataFrame,
    positions: pd.Series,
    cost_bps: float = DEFAULT_COST_BPS,
    n_windows: int = 5,
    is_frac: float = 0.7,
    periods_per_year: int = TRADING_DAYS_PER_YEAR,
) -> dict:
    """
    Compute walk-forward in-sample and out-of-sample metrics for one
    (strategy, asset) pair. Positions/returns are computed once over the full
    history (so indicators get proper warm-up), then sliced into the 5
    windows' in-sample and out-of-sample portions, which are stitched back
    together within each bucket before scoring.
    """
    n = len(df)
    is_mask, oos_mask = walk_forward_masks(n, n_windows, is_frac)

    ret = strategy_returns(df, positions, cost_bps)
    changed = (positions != positions.shift(1)).fillna(False)

    is_returns = ret[is_mask]
    oos_returns = ret[oos_mask]
    oos_positions = positions[oos_mask]

    return {
        "is_sharpe": sharpe_ratio(is_returns, periods_per_year),
        "oos_sharpe": sharpe_ratio(oos_returns, periods_per_year),
        "oos_max_drawdown": max_drawdown(oos_returns),
        "oos_trades": int(changed[oos_mask].sum()),
        "oos_returns": oos_returns,
        "oos_positions": oos_positions,
    }


# ===========================================================================
# 3. SWEEP
# ===========================================================================

def run_sweep(
    data: dict[str, pd.DataFrame],
    configs: list[tuple[str, Callable, dict, str]],
    cost_bps: float = DEFAULT_COST_BPS,
    cost_overrides: dict | None = None,
    n_windows: int = 5,
    is_frac: float = 0.7,
    verbose: bool = True,
) -> pd.DataFrame:
    """Run every (config x asset) backtest through walk-forward validation."""
    rows = []
    total = len(data) * len(configs)
    done = 0

    for asset, df in data.items():
        asset_cost = cost_bps_for(asset, cost_bps, cost_overrides)
        for name, func, params, category in configs:
            try:
                positions = func(df, **params)
                wf = walk_forward_metrics(df, positions, asset_cost, n_windows, is_frac)
            except Exception as exc:
                wf = None
                if verbose:
                    print(f"  [skip] {asset} / {name}: {exc}")

            if wf is not None:
                rows.append({
                    "asset": asset,
                    "family": func.__name__.removeprefix("strat_"),
                    "category": category,
                    "config_name": name,
                    "params": json.dumps(params),
                    "cost_bps": asset_cost,
                    "is_sharpe": wf["is_sharpe"],
                    "oos_sharpe": wf["oos_sharpe"],
                    "oos_max_drawdown": wf["oos_max_drawdown"],
                    "oos_trades": wf["oos_trades"],
                })

            done += 1
            if verbose and done % 1000 == 0:
                print(f"  ... {done}/{total} backtests complete")

    if verbose:
        print(f"Sweep complete: {done}/{total} backtests attempted, {len(rows)} results recorded.")
    return pd.DataFrame(rows)


# ===========================================================================
# 4. SIX-FILTER SURVIVAL FUNNEL
# ===========================================================================

@dataclass
class FilterConfig:
    max_dd_floor: float = -0.35       # OOS max drawdown must be better (greater) than this
    min_oos_sharpe: float = 0.5       # OOS Sharpe must exceed this
    max_oos_sharpe: float = 2.5       # OOS Sharpe must stay below this (too good = the asset did the work)
    max_overfit_gap: float = 0.30     # OOS Sharpe can't exceed IS Sharpe by more than this fraction
    min_trades: int = 30              # OOS trade count must reach this for statistical relevance
    require_positive_is: bool = True  # IS Sharpe must be positive


def apply_filters(results: pd.DataFrame, cfg: FilterConfig = FilterConfig()) -> pd.DataFrame:
    """Annotate the sweep results with the six filter flags plus a combined `survived` column."""
    out = results.copy()
    out["passes_mdd"] = out["oos_max_drawdown"] > cfg.max_dd_floor
    out["passes_min_sharpe"] = out["oos_sharpe"] > cfg.min_oos_sharpe
    out["passes_max_sharpe"] = out["oos_sharpe"] < cfg.max_oos_sharpe
    out["passes_overfit_gap"] = out["oos_sharpe"] <= out["is_sharpe"] * (1 + cfg.max_overfit_gap)
    out["passes_min_trades"] = out["oos_trades"] >= cfg.min_trades
    out["passes_is_positive"] = out["is_sharpe"] > 0 if cfg.require_positive_is else True

    filter_cols = [
        "passes_mdd", "passes_min_sharpe", "passes_max_sharpe",
        "passes_overfit_gap", "passes_min_trades", "passes_is_positive",
    ]
    out["survived"] = out[filter_cols].all(axis=1)
    return out


def _pct(n: int, d: int) -> str:
    return f"{n / d:5.1%}" if d else "  n/a"


def print_funnel_report(flagged: pd.DataFrame, top_n: int = 20) -> None:
    total = len(flagged)
    if total == 0:
        print("No results to report.")
        return

    pos_oos = int((flagged["oos_sharpe"] > 0).sum())
    cleared_half = int((flagged["oos_sharpe"] > 0.5).sum())
    survivors = flagged[flagged["survived"]]
    n_survivors = len(survivors)

    print("\n" + "=" * 70)
    print("LAYER 2: SIX-FILTER SURVIVAL FUNNEL")
    print("=" * 70)
    print(f"Total backtests:                {total:6d}")
    print(f"  OOS Sharpe > 0:                {pos_oos:6d} ({_pct(pos_oos, total)})")
    print(f"  OOS Sharpe > 0.5:              {cleared_half:6d} ({_pct(cleared_half, total)})")
    print(f"  Survived all 6 filters:        {n_survivors:6d} ({_pct(n_survivors, total)})")

    print("\nSurvival rate by category:")
    cat_total = flagged.groupby("category").size()
    cat_survived = flagged.groupby("category")["survived"].sum()
    cat_mean_oos = survivors.groupby("category")["oos_sharpe"].mean()
    for cat in sorted(cat_total.index, key=lambda c: -(cat_survived[c] / cat_total[c])):
        t, s = int(cat_total[cat]), int(cat_survived[cat])
        mean_s = cat_mean_oos.get(cat, np.nan)
        mean_str = f"{mean_s:6.2f}" if not np.isnan(mean_s) else "   n/a"
        print(f"  {cat:12s}: {s:4d}/{t:4d} survived ({_pct(s, t)})  mean OOS Sharpe (survivors) = {mean_str}")

    print("\nSurvival rate by family:")
    fam_total = flagged.groupby("family").size()
    fam_survived = flagged.groupby("family")["survived"].sum()
    fam_mean_oos = survivors.groupby("family")["oos_sharpe"].mean()
    for fam in sorted(fam_total.index, key=lambda f: -(fam_survived[f] / fam_total[f])):
        t, s = int(fam_total[fam]), int(fam_survived[fam])
        if s == 0:
            continue
        mean_s = fam_mean_oos.get(fam, np.nan)
        mean_str = f"{mean_s:6.2f}" if not np.isnan(mean_s) else "   n/a"
        print(f"  {fam:28s}: {s:4d}/{t:4d} survived ({_pct(s, t)})  mean OOS Sharpe = {mean_str}")

    print(f"\nTop {min(top_n, n_survivors)} survivors by OOS Sharpe:")
    if n_survivors == 0:
        print("  (none)")
    else:
        top = survivors.sort_values("oos_sharpe", ascending=False).head(top_n)
        header = f"  {'config_name':30s} {'asset':10s} {'category':10s} {'is_sh':>7s} {'oos_sh':>7s} {'oos_mdd':>8s} {'trades':>7s}"
        print(header)
        for _, r in top.iterrows():
            print(
                f"  {r['config_name']:30s} {r['asset']:10s} {r['category']:10s} "
                f"{r['is_sharpe']:7.2f} {r['oos_sharpe']:7.2f} {r['oos_max_drawdown']:8.1%} {int(r['oos_trades']):7d}"
            )


# ===========================================================================
# 5. MAIN
# ===========================================================================

if __name__ == "__main__":
    print("=" * 70)
    print("LAYER 2: DATA + CONFIG GRID (via Layer 1)")
    print("=" * 70)
    data = L1.download_data()
    configs = L1.build_configs()
    print(f"\n{len(configs)} configs x {len(data)} assets = {len(configs) * len(data)} planned backtests")

    if not data:
        print("\nNo data downloaded (no network access?), skipping sweep.")
    else:
        print("\n" + "=" * 70)
        print("LAYER 2: WALK-FORWARD SWEEP")
        print("=" * 70)
        results = run_sweep(data, configs)

        flagged = apply_filters(results)
        flagged.to_csv("sweep_results.csv", index=False)
        print(f"\nWrote {len(flagged)} rows to sweep_results.csv")

        survivors = flagged[flagged["survived"]]
        survivors.to_csv("survivors.csv", index=False)
        print(f"Wrote {len(survivors)} rows to survivors.csv")

        print_funnel_report(flagged)
