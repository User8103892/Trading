"""
Layer 4 -- Cross-sectional momentum, a standalone check against the
single-asset momentum results from the main sweep.

The main sweep (Layer 2) only tests momentum asset-by-asset (`tsmom`,
`roc_momentum`) and it scores close to zero. The strongest documented form
of momentum in the literature is cross-sectional: rank assets against each
other and go long the winners / short the losers. This layer builds that,
scores it with the same walk-forward methodology as the main tester, and
reports the comparison honestly -- including if cross-sectional momentum
also fails.

Can be run directly as a script:

    python layer4_cross_sectional_momentum.py
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

import layer1_data_and_strategies as L1
import layer2_backtest_engine as L2

warnings.filterwarnings("ignore")

REBALANCE_EVERY = 21  # trading days, ~monthly

# label -> (lookback window in trading days, skip-most-recent in trading days)
LOOKBACKS = {
    "3m": {"window": 63, "skip": 0},
    "6m": {"window": 126, "skip": 0},
    "12m_minus_1m": {"window": 252, "skip": 21},
}

# closest single-asset tsmom lookback (in Layer 1's grid) to compare each bucket against.
# tsmom has no skip-last-month variant, so the 12m_minus_1m comparison is a slightly
# apples-to-oranges match -- called out explicitly in the report, not hidden.
SINGLE_ASSET_MATCH_LOOKBACK = {"3m": 63, "6m": 126, "12m_minus_1m": 252}


# ===========================================================================
# 1. PRICE PANEL
# ===========================================================================

def build_price_panel(data: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """
    Align every asset's Close price onto one common daily calendar.

    Uses the asset with the longest history as the reference trading
    calendar (this universe's ETFs/indices span the full 2010-2025 range),
    and forward-fills every other asset onto it. An asset that starts
    trading later (BTC-USD, ETH-USD) is simply NaN before its own start --
    it becomes eligible for ranking once it has enough lookback history.
    """
    ref_asset = max(data, key=lambda a: len(data[a]))
    ref_index = data[ref_asset].index
    panel = pd.DataFrame({a: df["Close"].reindex(ref_index).ffill() for a, df in data.items()})
    return panel


# ===========================================================================
# 2. CROSS-SECTIONAL RANK-AND-HOLD PORTFOLIO
# ===========================================================================

def _trailing_return(panel: pd.DataFrame, pos: int, window: int, skip: int) -> pd.Series:
    """Trailing return over `window` bars, ending `skip` bars before `pos`."""
    end = pos - skip
    start = end - window
    if start < 0:
        return pd.Series(np.nan, index=panel.columns)
    return panel.iloc[end] / panel.iloc[start] - 1.0


def cross_sectional_weights(
    panel: pd.DataFrame, window: int, skip: int, rebalance_every: int = REBALANCE_EVERY
) -> pd.DataFrame:
    """
    Daily weight matrix: every `rebalance_every` bars, rank assets by trailing
    return, go long the top third (equal-weight, sums to +1) and short the
    bottom third (equal-weight, sums to -1), flat on the middle third. Ranking
    at bar `pos` takes effect the following bar (no look-ahead), and weights
    are held constant until the next rebalance.
    """
    n = len(panel)
    min_history = window + skip
    weight_rows: dict = {}

    for pos in range(min_history, n, rebalance_every):
        tr = _trailing_return(panel, pos, window, skip).dropna()
        n_third = len(tr) // 3
        if n_third < 1:
            continue
        ranked = tr.sort_values(ascending=False)
        longs, shorts = ranked.index[:n_third], ranked.index[-n_third:]

        w = pd.Series(0.0, index=panel.columns)
        w[longs] = 1.0 / n_third
        w[shorts] = -1.0 / n_third

        effective_pos = min(pos + 1, n - 1)
        weight_rows[panel.index[effective_pos]] = w

    if not weight_rows:
        return pd.DataFrame(0.0, index=panel.index, columns=panel.columns)

    w_df = pd.DataFrame(weight_rows).T
    w_df = w_df.reindex(panel.index).ffill().fillna(0.0)
    return w_df


def cross_sectional_returns(
    panel: pd.DataFrame,
    weights: pd.DataFrame,
    cost_bps: float = L2.DEFAULT_COST_BPS,
    cost_overrides: dict | None = None,
) -> pd.Series:
    """Daily portfolio return: sum of per-asset weight x return, minus per-asset turnover cost."""
    asset_rets = panel.pct_change().fillna(0.0)
    turnover = weights.diff().abs().fillna(0.0)
    cost_bps_vec = pd.Series(
        {a: L2.cost_bps_for(a, cost_bps, cost_overrides) / 1e4 for a in panel.columns}
    )
    cost = (turnover * cost_bps_vec).sum(axis=1)
    gross = (weights * asset_rets).sum(axis=1)
    return gross - cost


# ===========================================================================
# 3. WALK-FORWARD SCORING (same methodology as Layer 2)
# ===========================================================================

def walk_forward_cross_sectional(
    panel: pd.DataFrame,
    weights: pd.DataFrame,
    cost_bps: float = L2.DEFAULT_COST_BPS,
    cost_overrides: dict | None = None,
    n_windows: int = 5,
    is_frac: float = 0.7,
) -> dict:
    returns = cross_sectional_returns(panel, weights, cost_bps, cost_overrides)
    n = len(returns)
    is_mask, oos_mask = L2.walk_forward_masks(n, n_windows, is_frac)
    is_returns, oos_returns = returns[is_mask], returns[oos_mask]
    return {
        "is_sharpe": L2.sharpe_ratio(is_returns),
        "oos_sharpe": L2.sharpe_ratio(oos_returns),
        "oos_max_drawdown": L2.max_drawdown(oos_returns),
        "returns": returns,
        "oos_returns": oos_returns,
    }


def per_window_breakdown(
    panel: pd.DataFrame,
    returns: pd.Series,
    n_windows: int = 5,
    is_frac: float = 0.7,
) -> pd.DataFrame:
    """OOS Sharpe/return per individual walk-forward window, to check regime concentration."""
    n = len(returns)
    rows = []
    for i, window in enumerate(np.array_split(np.arange(n), n_windows), start=1):
        split = int(len(window) * is_frac)
        oos_idx = window[split:]
        if len(oos_idx) == 0:
            continue
        oos_ret = returns.iloc[oos_idx]
        rows.append({
            "window": i,
            "start": panel.index[oos_idx[0]].date(),
            "end": panel.index[oos_idx[-1]].date(),
            "oos_sharpe": L2.sharpe_ratio(oos_ret),
            "oos_total_return": float((1 + oos_ret).prod() - 1),
        })
    return pd.DataFrame(rows)


def regime_concentration(window_df: pd.DataFrame) -> tuple[float, str]:
    """Fraction of total |OOS return| coming from the single biggest window; flags concentration >50%."""
    if window_df.empty:
        return 0.0, "no data"
    abs_returns = window_df["oos_total_return"].abs()
    total = abs_returns.sum()
    if total == 0:
        return 0.0, "flat"
    share = abs_returns.max() / total
    best_window = int(window_df.loc[abs_returns.idxmax(), "window"])
    note = f"window {best_window} alone = {share:.0%} of total OOS |return|"
    if share > 0.5:
        note += " -- LEANS ON ONE REGIME"
    return float(share), note


# ===========================================================================
# 4. SINGLE-ASSET MOMENTUM COMPARISON (tsmom from Layer 1/2, run per asset)
# ===========================================================================

def single_asset_momentum_results(
    data: dict[str, pd.DataFrame], cost_bps: float = L2.DEFAULT_COST_BPS, cost_overrides: dict | None = None
) -> pd.DataFrame:
    """Run single-asset time-series momentum (tsmom) at the matching lookbacks, per asset."""
    rows = []
    for label, lookback in SINGLE_ASSET_MATCH_LOOKBACK.items():
        for asset, df in data.items():
            asset_cost = L2.cost_bps_for(asset, cost_bps, cost_overrides)
            positions = L1.strat_tsmom(df, lookback=lookback)
            wf = L2.walk_forward_metrics(df, positions, asset_cost)
            rows.append({
                "lookback_label": label,
                "asset": asset,
                "oos_sharpe": wf["oos_sharpe"],
                "oos_max_drawdown": wf["oos_max_drawdown"],
            })
    return pd.DataFrame(rows)


# ===========================================================================
# 5. MAIN
# ===========================================================================

if __name__ == "__main__":
    print("=" * 70)
    print("LAYER 4: CROSS-SECTIONAL MOMENTUM (standalone check)")
    print("=" * 70)
    data = L1.download_data()

    if not data:
        print("\nNo data downloaded (no network access?), stopping.")
    else:
        print(f"\nUniverse: {len(data)} assets (same min-history filter as Layer 1/2)")
        panel = build_price_panel(data)

        summary_rows = []
        window_rows = []

        for label, cfg in LOOKBACKS.items():
            weights = cross_sectional_weights(panel, cfg["window"], cfg["skip"])
            wf = walk_forward_cross_sectional(panel, weights)
            windows = per_window_breakdown(panel, wf["returns"])
            windows.insert(0, "lookback_label", label)
            window_rows.append(windows)
            share, note = regime_concentration(windows)

            summary_rows.append({
                "lookback_label": label,
                "window_days": cfg["window"],
                "skip_days": cfg["skip"],
                "cross_sectional_is_sharpe": wf["is_sharpe"],
                "cross_sectional_oos_sharpe": wf["oos_sharpe"],
                "cross_sectional_oos_max_drawdown": wf["oos_max_drawdown"],
                "regime_concentration_share": share,
                "regime_note": note,
            })

        summary = pd.DataFrame(summary_rows)
        windows_df = pd.concat(window_rows, ignore_index=True)

        single = single_asset_momentum_results(data)
        single_agg = single.groupby("lookback_label").agg(
            single_asset_mean_oos_sharpe=("oos_sharpe", "mean"),
            single_asset_median_oos_sharpe=("oos_sharpe", "median"),
            single_asset_mean_oos_max_drawdown=("oos_max_drawdown", "mean"),
        ).reset_index()

        comparison = summary.merge(single_agg, on="lookback_label")
        comparison["cross_sectional_beats_single_asset"] = (
            comparison["cross_sectional_oos_sharpe"] > comparison["single_asset_mean_oos_sharpe"]
        )

        comparison.to_csv("cross_sectional_momentum.csv", index=False)
        windows_df.to_csv("cross_sectional_momentum_windows.csv", index=False)

        print("\n" + "=" * 70)
        print("LAYER 4: CROSS-SECTIONAL vs SINGLE-ASSET MOMENTUM (out-of-sample)")
        print("=" * 70)
        header = (
            f"  {'lookback':14s} {'cross-sec Sh':>12s} {'cross-sec MDD':>13s} "
            f"{'single-asset Sh':>16s} {'single-asset MDD':>17s}"
        )
        print(header)
        for _, r in comparison.iterrows():
            print(
                f"  {r['lookback_label']:14s} {r['cross_sectional_oos_sharpe']:12.2f} "
                f"{r['cross_sectional_oos_max_drawdown']:13.1%} "
                f"{r['single_asset_mean_oos_sharpe']:16.2f} {r['single_asset_mean_oos_max_drawdown']:17.1%}"
            )

        print("\nVerdict:")
        for _, r in comparison.iterrows():
            verb = "beats" if r["cross_sectional_beats_single_asset"] else "does NOT beat"
            gap = r["cross_sectional_oos_sharpe"] - r["single_asset_mean_oos_sharpe"]
            print(
                f"  [{r['lookback_label']}] cross-sectional (OOS Sharpe {r['cross_sectional_oos_sharpe']:.2f}) "
                f"{verb} single-asset momentum (mean OOS Sharpe {r['single_asset_mean_oos_sharpe']:.2f}), gap = {gap:+.2f}"
            )
            if r["lookback_label"] == "12m_minus_1m":
                print("    note: single-asset tsmom has no skip-last-month variant -- this comparison uses "
                      "plain 12-month tsmom, not an exact match.")

        print("\nRegime concentration (out-of-sample, per lookback):")
        for _, r in comparison.iterrows():
            print(f"  [{r['lookback_label']}] {r['regime_note']}")

        print(f"\nWrote {len(comparison)} rows to cross_sectional_momentum.csv")
        print(f"Wrote {len(windows_df)} rows to cross_sectional_momentum_windows.csv")
