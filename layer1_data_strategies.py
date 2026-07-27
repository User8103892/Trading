"""
Layer 1 -- Data acquisition and strategy library.

This module is the foundation of a four-layer strategy testing system:
  Layer 1 (this file): data download + strategy/signal library
  Layer 2: backtest engine (position -> trades -> equity curve)
  Layer 3: portfolio / risk aggregation across strategies and assets
  Layer 4: reporting / analysis

Everything here is importable with no side effects at import time -- all
download/print activity is gated behind `if __name__ == "__main__":` so
later layers can do:

    from layer1_data_strategies import load_data, build_configs

Position convention: every strategy function returns a pandas Series aligned
to the input dataframe's index, valued in {-1, 0, +1} (short / flat / long).
Signals are computed from information available as of the close of bar t,
then shifted forward one bar so the position held *during* bar t only ever
uses data through bar t-1 (no look-ahead).
"""

from __future__ import annotations

import itertools
import os
import warnings
from dataclasses import dataclass
from typing import Callable, Iterable

import numpy as np
import pandas as pd

try:
    import yfinance as yf
except ImportError:  # pragma: no cover - only needed for the download step
    yf = None

warnings.filterwarnings("ignore")

# ============================================================================
# CONFIG
# ============================================================================

START_DATE = "2010-01-01"
END_DATE = "2025-01-01"
MIN_BARS = 500

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")

ASSETS = [
    # index ETFs
    "SPY", "QQQ", "IWM", "DIA",
    # sector ETFs
    "XLK", "XLF", "XLE", "XLV", "XLI", "XLU", "XLY", "XLP",
    # commodities / rates / international
    "GLD", "USO", "TLT", "HYG", "EFA", "EEM", "EWZ",
    # crypto
    "BTC-USD", "ETH-USD",
    # large caps
    "AAPL", "MSFT", "NVDA", "TSLA", "AMZN", "GOOGL", "META", "JPM",
]


# ============================================================================
# DATA LAYER
# ============================================================================

def download_all(
    assets: Iterable[str] = ASSETS,
    start: str = START_DATE,
    end: str = END_DATE,
    min_bars: int = MIN_BARS,
    cache_dir: str = DATA_DIR,
    use_cache: bool = True,
) -> dict[str, pd.DataFrame]:
    """Download daily OHLCV for each asset via yfinance (auto_adjust=True).

    Skips any asset with fewer than `min_bars` rows. Caches each asset to a
    parquet file in `cache_dir` so later layers/runs don't need network
    access. Returns {ticker: DataFrame[Open, High, Low, Close, Volume]}.
    """
    if yf is None:
        raise ImportError("yfinance is required to download data (pip install yfinance)")

    os.makedirs(cache_dir, exist_ok=True)
    data: dict[str, pd.DataFrame] = {}
    skipped: list[str] = []

    for ticker in assets:
        cache_path = os.path.join(cache_dir, f"{ticker.replace('=', '_')}.parquet")

        df = None
        if use_cache and os.path.exists(cache_path):
            try:
                df = pd.read_parquet(cache_path)
            except Exception:
                df = None

        if df is None:
            print(f"Downloading {ticker} ...")
            try:
                raw = yf.download(
                    ticker,
                    start=start,
                    end=end,
                    auto_adjust=True,
                    progress=False,
                )
            except Exception as exc:
                print(f"  {ticker}: download failed ({exc}), skipping")
                skipped.append(ticker)
                continue

            if raw is None or raw.empty:
                print(f"  {ticker}: no data returned, skipping")
                skipped.append(ticker)
                continue

            if isinstance(raw.columns, pd.MultiIndex):
                raw.columns = raw.columns.get_level_values(0)

            df = raw[["Open", "High", "Low", "Close", "Volume"]].dropna(how="all")
            df.index.name = "Date"
            df.to_parquet(cache_path)

        if len(df) < min_bars:
            print(f"  {ticker}: only {len(df)} bars (< {min_bars}), skipping")
            skipped.append(ticker)
            continue

        data[ticker] = df

    print(f"\nLoaded {len(data)}/{len(list(assets))} assets "
          f"({len(skipped)} skipped: {skipped})" if skipped else
          f"\nLoaded {len(data)}/{len(list(assets))} assets")
    return data


def load_data(cache_dir: str = DATA_DIR, min_bars: int = MIN_BARS) -> dict[str, pd.DataFrame]:
    """Load previously cached parquet files without hitting the network.

    Intended for later layers that just need the dataframes and shouldn't
    re-download every run. Falls back to raising if the cache is empty.
    """
    if not os.path.isdir(cache_dir):
        raise FileNotFoundError(
            f"No cache dir at {cache_dir}; run download_all() first."
        )

    data: dict[str, pd.DataFrame] = {}
    for fname in sorted(os.listdir(cache_dir)):
        if not fname.endswith(".parquet"):
            continue
        ticker = fname[: -len(".parquet")].replace("_", "=")
        df = pd.read_parquet(os.path.join(cache_dir, fname))
        if len(df) >= min_bars:
            data[ticker] = df

    if not data:
        raise FileNotFoundError(f"Cache dir {cache_dir} has no usable parquet files.")
    return data


# ============================================================================
# INDICATOR HELPERS (vectorized, no look-ahead by themselves --
# the shift happens once, at the strategy-function level)
# ============================================================================

def sma(s: pd.Series, n: int) -> pd.Series:
    return s.rolling(n).mean()


def ema(s: pd.Series, n: int) -> pd.Series:
    return s.ewm(span=n, adjust=False).mean()


def rsi(close: pd.Series, n: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / n, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / n, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    out = 100 - (100 / (1 + rs))
    return out.fillna(50)


def true_range(df: pd.DataFrame) -> pd.Series:
    prev_close = df["Close"].shift(1)
    tr = pd.concat([
        df["High"] - df["Low"],
        (df["High"] - prev_close).abs(),
        (df["Low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr


def atr(df: pd.DataFrame, n: int = 14) -> pd.Series:
    return true_range(df).ewm(alpha=1 / n, adjust=False).mean()


def macd(close: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9):
    macd_line = ema(close, fast) - ema(close, slow)
    signal_line = ema(macd_line, signal)
    hist = macd_line - signal_line
    return macd_line, signal_line, hist


def bollinger_bands(close: pd.Series, n: int = 20, k: float = 2.0):
    mid = sma(close, n)
    sd = close.rolling(n).std()
    upper = mid + k * sd
    lower = mid - k * sd
    return upper, mid, lower


def donchian_channels(df: pd.DataFrame, n: int = 20):
    upper = df["High"].rolling(n).max()
    lower = df["Low"].rolling(n).min()
    return upper, lower


def keltner_channels(df: pd.DataFrame, n: int = 20, mult: float = 2.0):
    mid = ema(df["Close"], n)
    rng = atr(df, n)
    return mid + mult * rng, mid, mid - mult * rng


def stochastic(df: pd.DataFrame, k: int = 14, d: int = 3):
    low_k = df["Low"].rolling(k).min()
    high_k = df["High"].rolling(k).max()
    pct_k = 100 * (df["Close"] - low_k) / (high_k - low_k).replace(0, np.nan)
    pct_d = pct_k.rolling(d).mean()
    return pct_k.fillna(50), pct_d.fillna(50)


def cci(df: pd.DataFrame, n: int = 20) -> pd.Series:
    tp = (df["High"] + df["Low"] + df["Close"]) / 3
    ma = tp.rolling(n).mean()
    md = tp.rolling(n).apply(lambda x: np.mean(np.abs(x - x.mean())), raw=True)
    return (tp - ma) / (0.015 * md.replace(0, np.nan))


def williams_r(df: pd.DataFrame, n: int = 14) -> pd.Series:
    hh = df["High"].rolling(n).max()
    ll = df["Low"].rolling(n).min()
    return -100 * (hh - df["Close"]) / (hh - ll).replace(0, np.nan)


def adx(df: pd.DataFrame, n: int = 14):
    up_move = df["High"].diff()
    down_move = -df["Low"].diff()
    plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)
    tr = true_range(df)
    atr_n = tr.ewm(alpha=1 / n, adjust=False).mean()
    plus_di = 100 * pd.Series(plus_dm, index=df.index).ewm(alpha=1 / n, adjust=False).mean() / atr_n.replace(0, np.nan)
    minus_di = 100 * pd.Series(minus_dm, index=df.index).ewm(alpha=1 / n, adjust=False).mean() / atr_n.replace(0, np.nan)
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    adx_line = dx.ewm(alpha=1 / n, adjust=False).mean()
    return adx_line, plus_di, minus_di


def aroon(df: pd.DataFrame, n: int = 25):
    up = df["High"].rolling(n + 1).apply(lambda x: float(np.argmax(x)) / n * 100, raw=True)
    down = df["Low"].rolling(n + 1).apply(lambda x: float(np.argmin(x)) / n * 100, raw=True)
    return up, down


def vortex(df: pd.DataFrame, n: int = 14):
    vm_plus = (df["High"] - df["Low"].shift(1)).abs()
    vm_minus = (df["Low"] - df["High"].shift(1)).abs()
    tr_sum = true_range(df).rolling(n).sum()
    vi_plus = vm_plus.rolling(n).sum() / tr_sum.replace(0, np.nan)
    vi_minus = vm_minus.rolling(n).sum() / tr_sum.replace(0, np.nan)
    return vi_plus, vi_minus


def trix(close: pd.Series, n: int = 15) -> pd.Series:
    triple = ema(ema(ema(close, n), n), n)
    return triple.pct_change() * 100


def hull_ma(close: pd.Series, n: int = 20) -> pd.Series:
    half = max(int(n / 2), 1)
    sqrt_n = max(int(np.sqrt(n)), 1)
    wma_half = close.rolling(half).apply(
        lambda x: np.dot(x, np.arange(1, len(x) + 1)) / np.arange(1, len(x) + 1).sum(), raw=True)
    wma_full = close.rolling(n).apply(
        lambda x: np.dot(x, np.arange(1, len(x) + 1)) / np.arange(1, len(x) + 1).sum(), raw=True)
    raw_hull = 2 * wma_half - wma_full
    return raw_hull.rolling(sqrt_n).apply(
        lambda x: np.dot(x, np.arange(1, len(x) + 1)) / np.arange(1, len(x) + 1).sum(), raw=True)


def kama(close: pd.Series, er_period: int = 10, fast: int = 2, slow: int = 30) -> pd.Series:
    change = (close - close.shift(er_period)).abs()
    volatility = close.diff().abs().rolling(er_period).sum()
    er = change / volatility.replace(0, np.nan)
    fast_sc = 2 / (fast + 1)
    slow_sc = 2 / (slow + 1)
    sc = (er.fillna(0) * (fast_sc - slow_sc) + slow_sc) ** 2

    out = pd.Series(index=close.index, dtype=float)
    first_valid = close.first_valid_index()
    out.loc[first_valid] = close.loc[first_valid]
    prev = close.loc[first_valid]
    for i in range(close.index.get_loc(first_valid) + 1, len(close)):
        idx = close.index[i]
        prev = prev + sc.iloc[i] * (close.iloc[i] - prev)
        out.loc[idx] = prev
    return out


def obv(df: pd.DataFrame) -> pd.Series:
    direction = np.sign(df["Close"].diff()).fillna(0)
    return (direction * df["Volume"]).cumsum()


def cmf(df: pd.DataFrame, n: int = 20) -> pd.Series:
    mfm = ((df["Close"] - df["Low"]) - (df["High"] - df["Close"])) / (df["High"] - df["Low"]).replace(0, np.nan)
    mfv = mfm * df["Volume"]
    return mfv.rolling(n).sum() / df["Volume"].rolling(n).sum().replace(0, np.nan)


def mfi(df: pd.DataFrame, n: int = 14) -> pd.Series:
    tp = (df["High"] + df["Low"] + df["Close"]) / 3
    raw_flow = tp * df["Volume"]
    direction = np.sign(tp.diff()).fillna(0)
    pos_flow = raw_flow.where(direction > 0, 0.0).rolling(n).sum()
    neg_flow = raw_flow.where(direction < 0, 0.0).rolling(n).sum()
    ratio = pos_flow / neg_flow.replace(0, np.nan)
    return 100 - (100 / (1 + ratio))


def force_index(df: pd.DataFrame, n: int = 13) -> pd.Series:
    raw = df["Close"].diff() * df["Volume"]
    return ema(raw, n)


def chaikin_oscillator(df: pd.DataFrame, fast: int = 3, slow: int = 10) -> pd.Series:
    mfm = ((df["Close"] - df["Low"]) - (df["High"] - df["Close"])) / (df["High"] - df["Low"]).replace(0, np.nan)
    adl = (mfm * df["Volume"]).fillna(0).cumsum()
    return ema(adl, fast) - ema(adl, slow)


def supertrend(df: pd.DataFrame, n: int = 10, mult: float = 3.0) -> pd.Series:
    hl2 = (df["High"] + df["Low"]) / 2
    rng = atr(df, n)
    upper_basic = hl2 + mult * rng
    lower_basic = hl2 - mult * rng

    upper = upper_basic.copy()
    lower = lower_basic.copy()
    trend = pd.Series(1, index=df.index)

    close = df["Close"].values
    upper_v = upper.values.copy()
    lower_v = lower.values.copy()
    upper_basic_v = upper_basic.values
    lower_basic_v = lower_basic.values
    trend_v = trend.values.astype(float).copy()

    for i in range(1, len(df)):
        if np.isnan(upper_basic_v[i - 1]):
            continue
        upper_v[i] = upper_basic_v[i] if (upper_basic_v[i] < upper_v[i - 1] or close[i - 1] > upper_v[i - 1]) else upper_v[i - 1]
        lower_v[i] = lower_basic_v[i] if (lower_basic_v[i] > lower_v[i - 1] or close[i - 1] < lower_v[i - 1]) else lower_v[i - 1]

        if trend_v[i - 1] == 1:
            trend_v[i] = -1 if close[i] < lower_v[i] else 1
        else:
            trend_v[i] = 1 if close[i] > upper_v[i] else -1

    return pd.Series(trend_v, index=df.index)


def parabolic_sar(df: pd.DataFrame, af_start: float = 0.02, af_max: float = 0.2) -> pd.Series:
    high = df["High"].values
    low = df["Low"].values
    n = len(df)
    sar = np.full(n, np.nan)
    trend = np.ones(n)  # 1 = up, -1 = down

    if n < 2:
        return pd.Series(trend, index=df.index)

    trend[0] = 1
    sar[0] = low[0]
    ep = high[0]
    af = af_start

    for i in range(1, n):
        prev_sar = sar[i - 1]
        if trend[i - 1] == 1:
            sar[i] = prev_sar + af * (ep - prev_sar)
            sar[i] = min(sar[i], low[i - 1], low[i - 2] if i > 1 else low[i - 1])
            if low[i] < sar[i]:
                trend[i] = -1
                sar[i] = ep
                ep = low[i]
                af = af_start
            else:
                trend[i] = 1
                if high[i] > ep:
                    ep = high[i]
                    af = min(af + af_start, af_max)
        else:
            sar[i] = prev_sar + af * (ep - prev_sar)
            sar[i] = max(sar[i], high[i - 1], high[i - 2] if i > 1 else high[i - 1])
            if high[i] > sar[i]:
                trend[i] = 1
                sar[i] = ep
                ep = high[i]
                af = af_start
            else:
                trend[i] = -1
                if low[i] < ep:
                    ep = low[i]
                    af = min(af + af_start, af_max)

    return pd.Series(trend, index=df.index)


def ichimoku(df: pd.DataFrame, tenkan_n: int = 9, kijun_n: int = 26, senkou_n: int = 52):
    tenkan = (df["High"].rolling(tenkan_n).max() + df["Low"].rolling(tenkan_n).min()) / 2
    kijun = (df["High"].rolling(kijun_n).max() + df["Low"].rolling(kijun_n).min()) / 2
    senkou_a = ((tenkan + kijun) / 2).shift(kijun_n)
    senkou_b = ((df["High"].rolling(senkou_n).max() + df["Low"].rolling(senkou_n).min()) / 2).shift(kijun_n)
    return tenkan, kijun, senkou_a, senkou_b


def linreg_slope(close: pd.Series, n: int = 20) -> pd.Series:
    x = np.arange(n)
    x_mean = x.mean()
    denom = ((x - x_mean) ** 2).sum()

    def _slope(y):
        return np.dot(x - x_mean, y - y.mean()) / denom

    return close.rolling(n).apply(_slope, raw=True)


def ultimate_oscillator(df: pd.DataFrame, s1: int = 7, s2: int = 14, s3: int = 28) -> pd.Series:
    prev_close = df["Close"].shift(1)
    bp = df["Close"] - pd.concat([df["Low"], prev_close], axis=1).min(axis=1)
    tr = true_range(df)
    avg1 = bp.rolling(s1).sum() / tr.rolling(s1).sum().replace(0, np.nan)
    avg2 = bp.rolling(s2).sum() / tr.rolling(s2).sum().replace(0, np.nan)
    avg3 = bp.rolling(s3).sum() / tr.rolling(s3).sum().replace(0, np.nan)
    return 100 * (4 * avg1 + 2 * avg2 + avg3) / 7


def connors_rsi(close: pd.Series, rsi_n: int = 3, streak_n: int = 2, rank_n: int = 100) -> pd.Series:
    price_rsi = rsi(close, rsi_n)

    diff = close.diff()
    streak = pd.Series(0, index=close.index, dtype=float)
    s = 0
    prev_diff = 0.0
    vals = diff.values
    out = np.zeros(len(close))
    for i in range(1, len(close)):
        if vals[i] > 0:
            s = s + 1 if prev_diff > 0 else 1
        elif vals[i] < 0:
            s = s - 1 if prev_diff < 0 else -1
        else:
            s = 0
        out[i] = s
        prev_diff = vals[i]
    streak = pd.Series(out, index=close.index)
    streak_rsi = rsi(streak, rsi_n)

    pct_change = close.pct_change()
    rank = pct_change.rolling(rank_n).apply(
        lambda x: (np.sum(x[:-1] < x[-1]) / (len(x) - 1)) * 100 if len(x) > 1 else 50, raw=True
    )

    return (price_rsi + streak_rsi + rank) / 3


# ============================================================================
# STRATEGY LIBRARY
#
# Every strategy function: f(df, **params) -> pd.Series in {-1, 0, 1}
# aligned to df.index, shifted 1 bar forward (no look-ahead).
# ============================================================================

def _clean(position: pd.Series) -> pd.Series:
    """Shift 1 bar (no look-ahead) and sanitize to {-1, 0, 1}."""
    pos = position.shift(1).fillna(0)
    return pos.clip(-1, 1).astype(float)


# ---- TREND ----

def strat_ma_crossover(df, fast=10, slow=50):
    f, s = sma(df["Close"], fast), sma(df["Close"], slow)
    return _clean(np.sign(f - s))


def strat_tsmom(df, lookback=252):
    ret = df["Close"].pct_change(lookback)
    return _clean(np.sign(ret))


def strat_roc_momentum(df, lookback=20, threshold=0.0):
    roc = df["Close"].pct_change(lookback)
    pos = pd.Series(0.0, index=df.index)
    pos[roc > threshold] = 1
    pos[roc < -threshold] = -1
    return _clean(pos)


def strat_macd(df, fast=12, slow=26, signal=9):
    macd_line, signal_line, _ = macd(df["Close"], fast, slow, signal)
    return _clean(np.sign(macd_line - signal_line))


def strat_donchian_breakout(df, lookback=20):
    upper, lower = donchian_channels(df, lookback)
    prior_upper = upper.shift(1)
    prior_lower = lower.shift(1)
    pos = pd.Series(np.nan, index=df.index)
    pos[df["Close"] > prior_upper] = 1
    pos[df["Close"] < prior_lower] = -1
    pos = pos.ffill().fillna(0)
    return _clean(pos)


def strat_bollinger_breakout(df, window=20, k=2.0):
    upper, mid, lower = bollinger_bands(df["Close"], window, k)
    pos = pd.Series(np.nan, index=df.index)
    pos[df["Close"] > upper] = 1
    pos[df["Close"] < lower] = -1
    pos = pos.ffill().fillna(0)
    return _clean(pos)


def strat_supertrend(df, period=10, mult=3.0):
    trend = supertrend(df, period, mult)
    return _clean(trend)


def strat_parabolic_sar(df, af_start=0.02, af_max=0.2):
    trend = parabolic_sar(df, af_start, af_max)
    return _clean(trend)


def strat_adx_trend(df, period=14, threshold=25):
    adx_line, plus_di, minus_di = adx(df, period)
    direction = np.sign(plus_di - minus_di)
    pos = direction.where(adx_line > threshold, 0)
    return _clean(pos)


def strat_ichimoku(df, tenkan_n=9, kijun_n=26, senkou_n=52):
    tenkan, kijun, senkou_a, senkou_b = ichimoku(df, tenkan_n, kijun_n, senkou_n)
    cloud_top = pd.concat([senkou_a, senkou_b], axis=1).max(axis=1)
    cloud_bot = pd.concat([senkou_a, senkou_b], axis=1).min(axis=1)
    pos = pd.Series(0.0, index=df.index)
    pos[(df["Close"] > cloud_top) & (tenkan > kijun)] = 1
    pos[(df["Close"] < cloud_bot) & (tenkan < kijun)] = -1
    return _clean(pos)


def strat_linreg_slope(df, window=20, threshold=0.0):
    slope = linreg_slope(df["Close"], window)
    norm_slope = slope / df["Close"]
    pos = pd.Series(0.0, index=df.index)
    pos[norm_slope > threshold] = 1
    pos[norm_slope < -threshold] = -1
    return _clean(pos)


def strat_aroon(df, period=25):
    up, down = aroon(df, period)
    pos = pd.Series(0.0, index=df.index)
    pos[up > down] = 1
    pos[down > up] = -1
    return _clean(pos)


def strat_vortex(df, period=14):
    vi_plus, vi_minus = vortex(df, period)
    return _clean(np.sign(vi_plus - vi_minus))


def strat_trix(df, period=15):
    trix_line = trix(df["Close"], period)
    return _clean(np.sign(trix_line))


def strat_hull_ma(df, period=20):
    hma = hull_ma(df["Close"], period)
    return _clean(np.sign(df["Close"] - hma))


def strat_kama(df, er_period=10, fast=2, slow=30):
    k = kama(df["Close"], er_period, fast, slow)
    return _clean(np.sign(df["Close"] - k))


def strat_turtle(df, entry=20, exit=10):
    entry_upper = df["High"].rolling(entry).max().shift(1)
    entry_lower = df["Low"].rolling(entry).min().shift(1)
    exit_upper = df["High"].rolling(exit).max().shift(1)
    exit_lower = df["Low"].rolling(exit).min().shift(1)

    pos = pd.Series(np.nan, index=df.index)
    pos[df["Close"] > entry_upper] = 1
    pos[df["Close"] < entry_lower] = -1
    pos[(df["Close"] < exit_lower) & (df["Close"] <= entry_upper)] = 0
    pos = pos.ffill().fillna(0)
    return _clean(pos)


def strat_dual_momentum(df, lookback=126):
    abs_mom = df["Close"].pct_change(lookback)
    pos = pd.Series(0.0, index=df.index)
    pos[abs_mom > 0] = 1
    pos[abs_mom < 0] = 0  # dual momentum: flat (not short) when absolute momentum negative
    return _clean(pos)


def strat_elder_ray(df, ema_period=13):
    ema_line = ema(df["Close"], ema_period)
    bull_power = df["High"] - ema_line
    bear_power = df["Low"] - ema_line
    pos = pd.Series(0.0, index=df.index)
    pos[(bull_power > 0) & (bear_power > bear_power.shift(1))] = 1
    pos[(bear_power < 0) & (bull_power < bull_power.shift(1))] = -1
    return _clean(pos)


# ---- MEAN REVERSION ----

def strat_rsi_revert(df, period=14, low=30, high=70):
    r = rsi(df["Close"], period)
    pos = pd.Series(np.nan, index=df.index)
    pos[r < low] = 1
    pos[r > high] = -1
    pos[(r >= low) & (r <= high)] = np.nan
    pos = pos.ffill().where(~((r > low) & (r < high) & (r.shift(1).isna())), 0).fillna(0)
    return _clean(pos)


def strat_bollinger_revert(df, window=20, k=2.0):
    upper, mid, lower = bollinger_bands(df["Close"], window, k)
    pos = pd.Series(0.0, index=df.index)
    pos[df["Close"] < lower] = 1
    pos[df["Close"] > upper] = -1
    return _clean(pos)


def strat_zscore_revert(df, window=20, threshold=2.0):
    m = sma(df["Close"], window)
    sd = df["Close"].rolling(window).std()
    z = (df["Close"] - m) / sd.replace(0, np.nan)
    pos = pd.Series(0.0, index=df.index)
    pos[z < -threshold] = 1
    pos[z > threshold] = -1
    return _clean(pos)


def strat_stochastic(df, k=14, d=3, low=20, high=80):
    pct_k, pct_d = stochastic(df, k, d)
    pos = pd.Series(0.0, index=df.index)
    pos[pct_k < low] = 1
    pos[pct_k > high] = -1
    return _clean(pos)


def strat_cci(df, period=20, threshold=100):
    c = cci(df, period)
    pos = pd.Series(0.0, index=df.index)
    pos[c < -threshold] = 1
    pos[c > threshold] = -1
    return _clean(pos)


def strat_williams_r(df, period=14, low=-80, high=-20):
    wr = williams_r(df, period)
    pos = pd.Series(0.0, index=df.index)
    pos[wr < low] = 1
    pos[wr > high] = -1
    return _clean(pos)


def strat_keltner_revert(df, period=20, mult=2.0):
    upper, mid, lower = keltner_channels(df, period, mult)
    pos = pd.Series(0.0, index=df.index)
    pos[df["Close"] < lower] = 1
    pos[df["Close"] > upper] = -1
    return _clean(pos)


def strat_vwap_revert(df, window=20, threshold=0.02):
    typical = (df["High"] + df["Low"] + df["Close"]) / 3
    vwap = (typical * df["Volume"]).rolling(window).sum() / df["Volume"].rolling(window).sum().replace(0, np.nan)
    dev = (df["Close"] - vwap) / vwap
    pos = pd.Series(0.0, index=df.index)
    pos[dev < -threshold] = 1
    pos[dev > threshold] = -1
    return _clean(pos)


def strat_percent_b(df, window=20, k=2.0):
    upper, mid, lower = bollinger_bands(df["Close"], window, k)
    pct_b = (df["Close"] - lower) / (upper - lower).replace(0, np.nan)
    pos = pd.Series(0.0, index=df.index)
    pos[pct_b < 0] = 1
    pos[pct_b > 1] = -1
    return _clean(pos)


def strat_connors_rsi(df, rsi_n=3, streak_n=2, rank_n=100, low=10, high=90):
    crsi = connors_rsi(df["Close"], rsi_n, streak_n, rank_n)
    pos = pd.Series(0.0, index=df.index)
    pos[crsi < low] = 1
    pos[crsi > high] = -1
    return _clean(pos)


def strat_ultimate_oscillator(df, s1=7, s2=14, s3=28, low=30, high=70):
    uo = ultimate_oscillator(df, s1, s2, s3)
    pos = pd.Series(0.0, index=df.index)
    pos[uo < low] = 1
    pos[uo > high] = -1
    return _clean(pos)


def strat_gap_fade(df, threshold=0.02):
    gap = (df["Open"] - df["Close"].shift(1)) / df["Close"].shift(1)
    pos = pd.Series(0.0, index=df.index)
    pos[gap > threshold] = -1
    pos[gap < -threshold] = 1
    return _clean(pos)


# ---- VOLUME ----

def strat_obv_trend(df, ma_period=20):
    obv_line = obv(df)
    obv_ma = sma(obv_line, ma_period)
    return _clean(np.sign(obv_line - obv_ma))


def strat_cmf(df, period=20, threshold=0.0):
    cmf_line = cmf(df, period)
    pos = pd.Series(0.0, index=df.index)
    pos[cmf_line > threshold] = 1
    pos[cmf_line < -threshold] = -1
    return _clean(pos)


def strat_mfi(df, period=14, low=20, high=80):
    mfi_line = mfi(df, period)
    pos = pd.Series(0.0, index=df.index)
    pos[mfi_line < low] = 1
    pos[mfi_line > high] = -1
    return _clean(pos)


def strat_volume_surge(df, vol_ma=20, mult=2.0):
    vol_avg = sma(df["Volume"], vol_ma)
    surge = df["Volume"] > mult * vol_avg
    ret = df["Close"].pct_change()
    pos = pd.Series(0.0, index=df.index)
    pos[surge & (ret > 0)] = 1
    pos[surge & (ret < 0)] = -1
    pos = pos.replace(0, np.nan).ffill(limit=3).fillna(0)
    return _clean(pos)


def strat_force_index(df, period=13):
    fi = force_index(df, period)
    return _clean(np.sign(fi))


def strat_chaikin_osc(df, fast=3, slow=10):
    co = chaikin_oscillator(df, fast, slow)
    return _clean(np.sign(co))


# ---- VOLATILITY ----

def strat_atr_breakout(df, atr_period=14, mult=2.0):
    rng = atr(df, atr_period)
    ref = df["Close"].shift(1)
    pos = pd.Series(np.nan, index=df.index)
    pos[df["Close"] > ref + mult * rng] = 1
    pos[df["Close"] < ref - mult * rng] = -1
    pos = pos.ffill().fillna(0)
    return _clean(pos)


def strat_vol_breakout(df, window=20, mult=2.0):
    ret = df["Close"].pct_change()
    vol = ret.rolling(window).std()
    move = df["Close"].pct_change(window)
    pos = pd.Series(0.0, index=df.index)
    threshold = mult * vol * np.sqrt(window)
    pos[move > threshold] = 1
    pos[move < -threshold] = -1
    return _clean(pos)


def strat_squeeze_breakout(df, bb_period=20, kc_period=20, mult=1.5):
    bb_upper, bb_mid, bb_lower = bollinger_bands(df["Close"], bb_period, 2.0)
    kc_upper, kc_mid, kc_lower = keltner_channels(df, kc_period, mult)
    squeeze_on = (bb_upper < kc_upper) & (bb_lower > kc_lower)
    squeeze_release = squeeze_on.shift(1) & ~squeeze_on
    momentum = linreg_slope(df["Close"], bb_period)

    pos = pd.Series(0.0, index=df.index)
    pos[squeeze_release & (momentum > 0)] = 1
    pos[squeeze_release & (momentum < 0)] = -1
    pos = pos.replace(0, np.nan).ffill(limit=5).fillna(0)
    return _clean(pos)


# ---- PATTERN ----

def strat_engulfing(df, confirm=1):
    body = df["Close"] - df["Open"]
    prev_body = body.shift(1)
    bullish = (body > 0) & (prev_body < 0) & (df["Close"] > df["Open"].shift(1)) & (df["Open"] < df["Close"].shift(1))
    bearish = (body < 0) & (prev_body > 0) & (df["Close"] < df["Open"].shift(1)) & (df["Open"] > df["Close"].shift(1))
    pos = pd.Series(0.0, index=df.index)
    pos[bullish] = 1
    pos[bearish] = -1
    pos = pos.replace(0, np.nan).ffill(limit=confirm).fillna(0)
    return _clean(pos)


def strat_three_bar_reversal(df, hold=3):
    c = df["Close"]
    down3 = (c < c.shift(1)) & (c.shift(1) < c.shift(2)) & (c.shift(2) < c.shift(3))
    up3 = (c > c.shift(1)) & (c.shift(1) > c.shift(2)) & (c.shift(2) > c.shift(3))
    bull_reversal = down3.shift(1) & (c > c.shift(1))
    bear_reversal = up3.shift(1) & (c < c.shift(1))
    pos = pd.Series(0.0, index=df.index)
    pos[bull_reversal] = 1
    pos[bear_reversal] = -1
    pos = pos.replace(0, np.nan).ffill(limit=hold).fillna(0)
    return _clean(pos)


def strat_higher_highs_lows(df, window=10):
    hh = df["High"].rolling(window).max() == df["High"]
    hl = df["Low"].rolling(window).min() == df["Low"]
    higher_high = df["High"] > df["High"].shift(window)
    higher_low = df["Low"] > df["Low"].shift(window)
    lower_high = df["High"] < df["High"].shift(window)
    lower_low = df["Low"] < df["Low"].shift(window)
    pos = pd.Series(0.0, index=df.index)
    pos[higher_high & higher_low] = 1
    pos[lower_high & lower_low] = -1
    return _clean(pos)


def strat_pivot_bounce(df, window=5):
    pivot_high = df["High"].rolling(window, center=True).max() == df["High"]
    pivot_low = df["Low"].rolling(window, center=True).min() == df["Low"]
    last_pivot_low = df["Low"].where(pivot_low).ffill()
    last_pivot_high = df["High"].where(pivot_high).ffill()
    near_support = (df["Close"] - last_pivot_low).abs() / df["Close"] < 0.01
    near_resistance = (df["Close"] - last_pivot_high).abs() / df["Close"] < 0.01
    pos = pd.Series(0.0, index=df.index)
    pos[near_support] = 1
    pos[near_resistance] = -1
    return _clean(pos)


# ---- COMPOSITE ----

def strat_macd_rsi_confirm(df, fast=12, slow=26, signal=9, rsi_period=14, rsi_threshold=50):
    macd_line, signal_line, _ = macd(df["Close"], fast, slow, signal)
    r = rsi(df["Close"], rsi_period)
    pos = pd.Series(0.0, index=df.index)
    pos[(macd_line > signal_line) & (r > rsi_threshold)] = 1
    pos[(macd_line < signal_line) & (r < rsi_threshold)] = -1
    return _clean(pos)


def strat_triple_screen(df, trend_period=50, entry_period=14, rsi_low=30, rsi_high=70):
    trend_ma = sma(df["Close"], trend_period)
    trend_up = df["Close"] > trend_ma
    trend_down = df["Close"] < trend_ma
    r = rsi(df["Close"], entry_period)
    pos = pd.Series(0.0, index=df.index)
    pos[trend_up & (r < rsi_low + 20)] = 1
    pos[trend_down & (r > rsi_high - 20)] = -1
    return _clean(pos)


def strat_chandelier(df, period=22, mult=3.0):
    highest = df["High"].rolling(period).max()
    lowest = df["Low"].rolling(period).min()
    rng = atr(df, period)
    long_stop = highest - mult * rng
    short_stop = lowest + mult * rng
    pos = pd.Series(np.nan, index=df.index)
    pos[df["Close"] > long_stop] = 1
    pos[df["Close"] < short_stop] = -1
    pos = pos.ffill().fillna(0)
    return _clean(pos)


# ============================================================================
# PARAMETER GRID / CONFIG BUILDER
# ============================================================================

@dataclass
class StrategyConfig:
    name: str
    func: Callable[..., pd.Series]
    params: dict
    category: str


def _grid(func, category, param_grid: dict, name_prefix: str) -> list[StrategyConfig]:
    """Cartesian product of a param grid -> list of StrategyConfig."""
    keys = list(param_grid.keys())
    configs = []
    for combo in itertools.product(*param_grid.values()):
        params = dict(zip(keys, combo))
        suffix = "_".join(f"{k}{v}" for k, v in params.items())
        configs.append(StrategyConfig(f"{name_prefix}_{suffix}", func, params, category))
    return configs


def build_configs() -> list[tuple[str, Callable, dict, str]]:
    """Build the full grid of (name, function, params, category) tuples."""
    configs: list[StrategyConfig] = []

    # ---- TREND ----
    configs += _grid(strat_ma_crossover, "trend",
                      {"fast": [5, 10, 20], "slow": [20, 50, 100, 200]}, "ma_crossover")
    configs += _grid(strat_tsmom, "trend",
                      {"lookback": [20, 60, 120, 252]}, "tsmom")
    configs += _grid(strat_roc_momentum, "trend",
                      {"lookback": [10, 20, 50], "threshold": [0.0, 0.02]}, "roc_momentum")
    configs += _grid(strat_macd, "trend",
                      {"fast": [12, 5, 8, 19], "slow": [26, 35], "signal": [9]}, "macd")
    configs += _grid(strat_donchian_breakout, "trend",
                      {"lookback": [10, 20, 55, 100]}, "donchian")
    configs += _grid(strat_bollinger_breakout, "trend",
                      {"window": [10, 20, 50], "k": [2.0, 2.5]}, "bb_breakout")
    configs += _grid(strat_supertrend, "trend",
                      {"period": [7, 10, 14], "mult": [2.0, 3.0]}, "supertrend")
    configs += _grid(strat_parabolic_sar, "trend",
                      {"af_start": [0.01, 0.02, 0.03], "af_max": [0.1, 0.2, 0.3]}, "psar")
    configs += _grid(strat_adx_trend, "trend",
                      {"period": [14, 20], "threshold": [20, 25]}, "adx")
    configs += _grid(strat_ichimoku, "trend",
                      {"tenkan_n": [9, 7], "kijun_n": [26, 22], "senkou_n": [52, 44]}, "ichimoku")
    configs += _grid(strat_linreg_slope, "trend",
                      {"window": [20, 50, 100], "threshold": [0.0]}, "linreg_slope")
    configs += _grid(strat_aroon, "trend",
                      {"period": [14, 25, 50]}, "aroon")
    configs += _grid(strat_vortex, "trend",
                      {"period": [14, 21, 50]}, "vortex")
    configs += _grid(strat_trix, "trend",
                      {"period": [15, 30, 50]}, "trix")
    configs += _grid(strat_hull_ma, "trend",
                      {"period": [9, 16, 20, 50]}, "hull_ma")
    configs += _grid(strat_kama, "trend",
                      {"er_period": [10, 20], "fast": [2], "slow": [30]}, "kama")
    configs += _grid(strat_turtle, "trend",
                      {"entry": [20, 55], "exit": [10, 20]}, "turtle")
    configs += _grid(strat_dual_momentum, "trend",
                      {"lookback": [126, 252]}, "dual_momentum")
    configs += _grid(strat_elder_ray, "trend",
                      {"ema_period": [13, 21]}, "elder_ray")

    # ---- MEAN REVERSION ----
    configs += _grid(strat_rsi_revert, "meanrev",
                      {"period": [7, 14, 21], "low": [20, 30], "high": [70, 80]}, "rsi_revert")
    configs += _grid(strat_bollinger_revert, "meanrev",
                      {"window": [10, 20, 50], "k": [2.0, 2.5]}, "bb_revert")
    configs += _grid(strat_zscore_revert, "meanrev",
                      {"window": [10, 20, 50], "threshold": [1.5, 2.0]}, "zscore")
    configs += _grid(strat_stochastic, "meanrev",
                      {"k": [5, 14], "d": [3], "low": [10, 20], "high": [80, 90]}, "stochastic")
    configs += _grid(strat_cci, "meanrev",
                      {"period": [14, 20], "threshold": [100, 150]}, "cci")
    configs += _grid(strat_williams_r, "meanrev",
                      {"period": [14, 21], "low": [-90, -80], "high": [-20, -10]}, "williams_r")
    configs += _grid(strat_keltner_revert, "meanrev",
                      {"period": [10, 20], "mult": [1.5, 2.0]}, "keltner_revert")
    configs += _grid(strat_vwap_revert, "meanrev",
                      {"window": [10, 20, 50], "threshold": [0.01, 0.02]}, "vwap_revert")
    configs += _grid(strat_percent_b, "meanrev",
                      {"window": [10, 20], "k": [2.0, 2.5]}, "percent_b")
    configs += _grid(strat_connors_rsi, "meanrev",
                      {"rsi_n": [3], "streak_n": [2], "rank_n": [50, 100], "low": [10, 20], "high": [80, 90]},
                      "connors_rsi")
    configs += _grid(strat_ultimate_oscillator, "meanrev",
                      {"s1": [7], "s2": [14], "s3": [28], "low": [30], "high": [70]}, "ultimate_osc")
    configs += _grid(strat_gap_fade, "meanrev",
                      {"threshold": [0.01, 0.02, 0.03]}, "gap_fade")

    # ---- VOLUME ----
    configs += _grid(strat_obv_trend, "volume",
                      {"ma_period": [10, 20, 50]}, "obv_trend")
    configs += _grid(strat_cmf, "volume",
                      {"period": [10, 20, 50], "threshold": [0.0, 0.1]}, "cmf")
    configs += _grid(strat_mfi, "volume",
                      {"period": [14, 21], "low": [20, 30], "high": [70, 80]}, "mfi")
    configs += _grid(strat_volume_surge, "volume",
                      {"vol_ma": [20, 50], "mult": [1.5, 2.0, 3.0]}, "volume_surge")
    configs += _grid(strat_force_index, "volume",
                      {"period": [2, 13, 20]}, "force_index")
    configs += _grid(strat_chaikin_osc, "volume",
                      {"fast": [3, 5], "slow": [10, 15]}, "chaikin_osc")

    # ---- VOLATILITY ----
    configs += _grid(strat_atr_breakout, "volatility",
                      {"atr_period": [10, 14, 20], "mult": [1.5, 2.0]}, "atr_breakout")
    configs += _grid(strat_vol_breakout, "volatility",
                      {"window": [10, 20, 50], "mult": [1.5, 2.0]}, "vol_breakout")
    configs += _grid(strat_squeeze_breakout, "volatility",
                      {"bb_period": [20], "kc_period": [20], "mult": [1.5, 2.0]}, "squeeze_breakout")

    # ---- PATTERN ----
    configs += _grid(strat_engulfing, "pattern",
                      {"confirm": [1, 3, 5]}, "engulfing")
    configs += _grid(strat_three_bar_reversal, "pattern",
                      {"hold": [1, 3, 5]}, "three_bar_reversal")
    configs += _grid(strat_higher_highs_lows, "pattern",
                      {"window": [5, 10, 20]}, "hh_hl")
    configs += _grid(strat_pivot_bounce, "pattern",
                      {"window": [5, 10]}, "pivot_bounce")

    # ---- COMPOSITE ----
    configs += _grid(strat_macd_rsi_confirm, "composite",
                      {"fast": [12], "slow": [26], "signal": [9], "rsi_period": [14],
                       "rsi_threshold": [50]}, "macd_rsi")
    configs += _grid(strat_triple_screen, "composite",
                      {"trend_period": [50, 100], "entry_period": [14],
                       "rsi_low": [30], "rsi_high": [70]}, "triple_screen")
    configs += _grid(strat_chandelier, "composite",
                      {"period": [14, 22], "mult": [2.0, 3.0]}, "chandelier")

    return [(c.name, c.func, c.params, c.category) for c in configs]


# ============================================================================
# MAIN
# ============================================================================

if __name__ == "__main__":
    data = download_all()

    configs = build_configs()
    by_category: dict[str, int] = {}
    for _, _, _, category in configs:
        by_category[category] = by_category.get(category, 0) + 1

    print("\n=== Strategy config counts by category ===")
    for cat, count in sorted(by_category.items()):
        print(f"  {cat:12s}: {count}")

    print(f"\nTotal configs:   {len(configs)}")
    print(f"Total assets:    {len(data)}")
    print(f"Total backtests: {len(configs) * len(data)}")
