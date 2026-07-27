"""
Layer 3 -- Robustness checks for the strategy testing system.

Builds on Layer 2's sweep + six-filter funnel. Two independent checks catch
survivors that only worked by luck or by one magic parameter setting:

  1. PARAMETER SENSITIVITY: for each strategy family, look at the spread of
     out-of-sample Sharpe across every parameter setting in that family. A
     family that only works at one exact setting and falls apart elsewhere
     is a curve-fit red flag; a tight spread with a high positive fraction
     means the edge doesn't depend on one magic number.

  2. BOOTSTRAP STRESS TEST: for each top survivor, resample its out-of-sample
     daily returns (with replacement, 200 draws by default) to build a
     distribution of alternate equity paths instead of relying on the single
     historical sequence. Report the 5th/50th/95th percentile Sharpe and the
     worst-case drawdown seen across all resamples, and flag the survivor
     solid or fragile accordingly.

Can be imported by later layers, or run directly as a script:

    python layer3_robustness.py
"""

from __future__ import annotations

import json
import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd

import layer1_data_and_strategies as L1
import layer2_backtest_engine as L2

warnings.filterwarnings("ignore")

# ===========================================================================
# 1. PARAMETER SENSITIVITY
# ===========================================================================

@dataclass
class SensitivityConfig:
    min_frac_positive: float = 0.6  # below this fraction-positive, a family with a survivor is flagged as curve-fit risk


def parameter_sensitivity(results: pd.DataFrame) -> pd.DataFrame:
    """
    For each strategy family, look at the out-of-sample Sharpe of every
    distinct parameter config in that family (averaged across assets first,
    so one noisy asset can't dominate), then report the mean, standard
    deviation, and positive-fraction of OOS Sharpe across those configs.
    """
    per_config = (
        results.groupby(["family", "category", "config_name"], as_index=False)
        .agg(oos_sharpe=("oos_sharpe", "mean"))
    )

    sens = (
        per_config.groupby("family")
        .agg(
            category=("category", "first"),
            n_configs=("config_name", "nunique"),
            mean_oos_sharpe=("oos_sharpe", "mean"),
            std_oos_sharpe=("oos_sharpe", "std"),
            frac_positive_oos=("oos_sharpe", lambda s: float((s > 0).mean())),
        )
        .reset_index()
    )
    sens["std_oos_sharpe"] = sens["std_oos_sharpe"].fillna(0.0)

    if "survived" in results.columns:
        has_survivor = results.groupby("family")["survived"].any()
        sens["has_survivor"] = sens["family"].map(has_survivor).fillna(False)
    else:
        sens["has_survivor"] = False

    return sens.sort_values("mean_oos_sharpe", ascending=False).reset_index(drop=True)


def flag_curve_fit_risk(sens: pd.DataFrame, cfg: SensitivityConfig = SensitivityConfig()) -> pd.DataFrame:
    """Flag families that produced a survivor despite a fragile family-wide profile."""
    out = sens.copy()
    out["curve_fit_risk"] = out["has_survivor"] & (out["frac_positive_oos"] < cfg.min_frac_positive)
    return out


def print_sensitivity_report(sens: pd.DataFrame) -> None:
    print("\n" + "=" * 70)
    print("LAYER 3: PARAMETER SENSITIVITY BY FAMILY")
    print("=" * 70)
    header = (
        f"  {'family':28s} {'category':10s} {'n_cfg':>5s} {'mean_oos':>9s} "
        f"{'std_oos':>8s} {'frac_pos':>9s}  {'note':s}"
    )
    print(header)
    for _, r in sens.iterrows():
        note = ""
        if r["has_survivor"] and r["curve_fit_risk"]:
            note = "SURVIVOR BUT CURVE-FIT RISK (family mostly doesn't work)"
        elif r["has_survivor"]:
            note = "survivor, family looks robust"
        print(
            f"  {r['family']:28s} {r['category']:10s} {r['n_configs']:5d} "
            f"{r['mean_oos_sharpe']:9.2f} {r['std_oos_sharpe']:8.2f} {r['frac_positive_oos']:9.1%}  {note}"
        )


# ===========================================================================
# 2. BOOTSTRAP STRESS TEST
# ===========================================================================

@dataclass
class BootstrapConfig:
    n_reshuffles: int = 200
    fragile_dd_threshold: float = -0.35  # same bar as the Layer 2 max-drawdown filter, applied to the worst resample
    seed: int | None = 42


def bootstrap_stress_test(oos_returns: pd.Series, cfg: BootstrapConfig = BootstrapConfig()) -> dict:
    """
    IID bootstrap resample (with replacement) of the daily OOS returns.

    Plain reshuffling (a permutation) leaves mean/std -- and therefore
    Sharpe -- exactly unchanged, since Sharpe doesn't depend on order; only
    drawdown is order-sensitive. Resampling with replacement instead lets
    both the composition and the order vary draw to draw, so it produces a
    genuine distribution of alternate-history Sharpe ratios and drawdowns
    rather than 200 copies of the same number.
    """
    values = np.asarray(oos_returns, dtype=float)
    n = len(values)
    if n == 0:
        return {
            "sharpe_p5": 0.0, "sharpe_p50": 0.0, "sharpe_p95": 0.0,
            "worst_case_drawdown": 0.0, "verdict": "fragile",
        }

    rng = np.random.default_rng(cfg.seed)
    sharpes = np.empty(cfg.n_reshuffles)
    drawdowns = np.empty(cfg.n_reshuffles)
    for i in range(cfg.n_reshuffles):
        sample = pd.Series(rng.choice(values, size=n, replace=True))
        sharpes[i] = L2.sharpe_ratio(sample)
        drawdowns[i] = L2.max_drawdown(sample)

    worst_case_dd = float(drawdowns.min())
    return {
        "sharpe_p5": float(np.percentile(sharpes, 5)),
        "sharpe_p50": float(np.percentile(sharpes, 50)),
        "sharpe_p95": float(np.percentile(sharpes, 95)),
        "worst_case_drawdown": worst_case_dd,
        "verdict": "solid" if worst_case_dd > cfg.fragile_dd_threshold else "fragile",
    }


def _reconstruct_oos_returns(row: pd.Series, data: dict[str, pd.DataFrame]) -> pd.Series:
    """Recompute a survivor's out-of-sample return series (not stored in sweep_results.csv)."""
    df = data[row["asset"]]
    func = getattr(L1, f"strat_{row['family']}")
    params = json.loads(row["params"])
    positions = func(df, **params)
    wf = L2.walk_forward_metrics(df, positions, cost_bps=row["cost_bps"])
    return wf["oos_returns"]


def run_bootstrap_on_survivors(
    survivors: pd.DataFrame,
    data: dict[str, pd.DataFrame],
    top_n: int = 20,
    cfg: BootstrapConfig = BootstrapConfig(),
    sens: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Bootstrap stress-test the top N survivors (by OOS Sharpe) and return a results table."""
    top = survivors.sort_values("oos_sharpe", ascending=False).head(top_n)
    family_verdict = {}
    if sens is not None:
        family_verdict = dict(zip(sens["family"], sens["curve_fit_risk"]))

    rows = []
    for _, r in top.iterrows():
        oos_returns = _reconstruct_oos_returns(r, data)
        stress = bootstrap_stress_test(oos_returns, cfg)
        rows.append({
            "asset": r["asset"],
            "family": r["family"],
            "category": r["category"],
            "config_name": r["config_name"],
            "params": r["params"],
            "historical_oos_sharpe": r["oos_sharpe"],
            "historical_oos_max_drawdown": r["oos_max_drawdown"],
            "bootstrap_sharpe_p5": stress["sharpe_p5"],
            "bootstrap_sharpe_p50": stress["sharpe_p50"],
            "bootstrap_sharpe_p95": stress["sharpe_p95"],
            "bootstrap_worst_case_drawdown": stress["worst_case_drawdown"],
            "verdict": stress["verdict"],
            "family_curve_fit_risk": family_verdict.get(r["family"], None),
        })
    return pd.DataFrame(rows)


def print_bootstrap_report(bootstrap_df: pd.DataFrame) -> None:
    print("\n" + "=" * 70)
    print("LAYER 3: BOOTSTRAP STRESS TEST (top survivors)")
    print("=" * 70)
    if bootstrap_df.empty:
        print("  (no survivors to stress-test)")
        return

    header = (
        f"  {'config_name':30s} {'asset':10s} {'hist_sh':>7s} {'p5':>6s} {'p50':>6s} "
        f"{'p95':>6s} {'worst_dd':>9s}  {'verdict':s}"
    )
    print(header)
    for _, r in bootstrap_df.iterrows():
        flag = r["verdict"].upper()
        if r["family_curve_fit_risk"]:
            flag += " (+curve-fit risk)"
        print(
            f"  {r['config_name']:30s} {r['asset']:10s} {r['historical_oos_sharpe']:7.2f} "
            f"{r['bootstrap_sharpe_p5']:6.2f} {r['bootstrap_sharpe_p50']:6.2f} {r['bootstrap_sharpe_p95']:6.2f} "
            f"{r['bootstrap_worst_case_drawdown']:9.1%}  {flag}"
        )

    n_solid = int((bootstrap_df["verdict"] == "solid").sum())
    n_fragile = int((bootstrap_df["verdict"] == "fragile").sum())
    print(f"\n  {n_solid} solid / {n_fragile} fragile out of {len(bootstrap_df)} stress-tested survivors.")


# ===========================================================================
# 3. MAIN
# ===========================================================================

if __name__ == "__main__":
    print("=" * 70)
    print("LAYER 3: DATA + SWEEP (via Layer 1 + Layer 2)")
    print("=" * 70)
    data = L1.download_data()
    configs = L1.build_configs()

    if not data:
        print("\nNo data downloaded (no network access?), stopping.")
    else:
        results = L2.run_sweep(data, configs)
        flagged = L2.apply_filters(results)
        flagged.to_csv("sweep_results.csv", index=False)
        survivors = flagged[flagged["survived"]]
        survivors.to_csv("survivors.csv", index=False)
        L2.print_funnel_report(flagged)

        print("\n" + "=" * 70)
        print("LAYER 3: ROBUSTNESS CHECKS")
        print("=" * 70)

        sens = parameter_sensitivity(flagged)
        sens = flag_curve_fit_risk(sens)
        sens.to_csv("param_sensitivity.csv", index=False)
        print_sensitivity_report(sens)

        bootstrap_df = run_bootstrap_on_survivors(survivors, data, top_n=20, sens=sens)
        bootstrap_df.to_csv("bootstrap_results.csv", index=False)
        print_bootstrap_report(bootstrap_df)
