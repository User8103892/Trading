"""
Layer 1 -- Data acquisition and strategy library for the strategy testing system.

This module is designed to be imported by later layers (backtest engine,
optimizer, reporting), and can also be run directly as a script:

    python layer1_data_and_strategies.py

Running it will:
  1. Download daily OHLCV bars for ~30 liquid assets via yfinance.
  2. Build the full strategy config grid (name, function, params, category).
  3. Sanity-check every strategy family against a sample of real data.
  4. Print summary counts.
"""

from __future__ import annotations

import itertools
import warnings
from typing import Callable

import numpy as np
import pandas as pd
import yfinance as yf

warnings.filterwarnings("ignore")

# ===========================================================================
# 1. UNIVERSE & DOWNLOAD CONFIG
# ===========================================================================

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

START_DATE = "2010-01-01"
END_DATE = "2025-01-01"
MIN_BARS = 500

OHLCV_COLS = ["Open", "High", "Low", "Close", "Volume"]


def download_data(
    assets: list[str] = ASSETS,
    start: str = START_DATE,
    end: str = END_DATE,
    min_bars: int = MIN_BARS,
    verbose: bool = True,
) -> dict[str, pd.DataFrame]:
    """Download daily OHLCV bars per ticker, dropping assets with too little history."""
    data: dict[str, pd.DataFrame] = {}
    skipped: list[str] = []

    for ticker in assets:
        try:
            try:
                df = yf.download(
                    ticker, start=start, end=end, auto_adjust=True,
                    progress=False, multi_level_index=False, threads=False,
                )
            except TypeError:
                # older yfinance without the multi_level_index kwarg
                df = yf.download(
                    ticker, start=start, end=end, auto_adjust=True,
                    progress=False, threads=False,
                )
        except Exception as exc:
            if verbose:
                print(f"  {ticker}: download failed ({exc})")
            skipped.append(ticker)
            continue

        if df is None or df.empty:
            if verbose:
                print(f"  {ticker}: no data returned, skipped")
            skipped.append(ticker)
            continue

        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)

        missing = [c for c in OHLCV_COLS if c not in df.columns]
        if missing:
            if verbose:
                print(f"  {ticker}: missing columns {missing}, skipped")
            skipped.append(ticker)
            continue

        df = df[OHLCV_COLS].dropna()
        if len(df) < min_bars:
            if verbose:
                print(f"  {ticker}: only {len(df)} bars (<{min_bars}), skipped")
            skipped.append(ticker)
            continue

        df.index.name = "Date"
        data[ticker] = df
        if verbose:
            print(f"  {ticker}: {len(df)} bars ({df.index[0].date()} to {df.index[-1].date()})")

    if verbose:
        print(f"\nDownloaded {len(data)}/{len(assets)} assets. Skipped ({len(skipped)}): {skipped}")
    return data


# ===========================================================================
# 2. INDICATOR HELPERS
# ===========================================================================

def sma(s: pd.Series, w: int) -> pd.Series:
    return s.rolling(w).mean()


def ema(s: pd.Series, w: int) -> pd.Series:
    return s.ewm(span=w, adjust=False).mean()


def stdev(s: pd.Series, w: int) -> pd.Series:
    return s.rolling(w).std()


def true_range(df: pd.DataFrame) -> pd.Series:
    prev_close = df["Close"].shift(1)
    tr = pd.concat(
        [df["High"] - df["Low"], (df["High"] - prev_close).abs(), (df["Low"] - prev_close).abs()],
        axis=1,
    ).max(axis=1)
    return tr


def atr(df: pd.DataFrame, w: int = 14) -> pd.Series:
    return true_range(df).ewm(alpha=1 / w, adjust=False).mean()


def rsi(s: pd.Series, w: int = 14) -> pd.Series:
    delta = s.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / w, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / w, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    out = 100 - 100 / (1 + rs)
    return out.fillna(50)


def macd_lines(s: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9):
    macd_line = ema(s, fast) - ema(s, slow)
    signal_line = ema(macd_line, signal)
    hist = macd_line - signal_line
    return macd_line, signal_line, hist


def bollinger(s: pd.Series, w: int = 20, k: float = 2.0):
    mid = sma(s, w)
    sd = stdev(s, w)
    return mid, mid + k * sd, mid - k * sd


def donchian(df: pd.DataFrame, w: int = 20):
    return df["High"].rolling(w).max(), df["Low"].rolling(w).min()


def stochastic(df: pd.DataFrame, k_w: int = 14, d_w: int = 3):
    low_min = df["Low"].rolling(k_w).min()
    high_max = df["High"].rolling(k_w).max()
    pct_k = 100 * (df["Close"] - low_min) / (high_max - low_min).replace(0, np.nan)
    pct_k = pct_k.fillna(50)
    pct_d = pct_k.rolling(d_w).mean()
    return pct_k, pct_d


def cci(df: pd.DataFrame, w: int = 20) -> pd.Series:
    tp = (df["High"] + df["Low"] + df["Close"]) / 3
    sma_tp = tp.rolling(w).mean()
    mad = tp.rolling(w).apply(lambda x: np.abs(x - x.mean()).mean(), raw=True)
    return (tp - sma_tp) / (0.015 * mad.replace(0, np.nan))


def williams_r(df: pd.DataFrame, w: int = 14) -> pd.Series:
    high_max = df["High"].rolling(w).max()
    low_min = df["Low"].rolling(w).min()
    return -100 * (high_max - df["Close"]) / (high_max - low_min).replace(0, np.nan)


def adx(df: pd.DataFrame, w: int = 14):
    up_move = df["High"].diff()
    down_move = -df["Low"].diff()
    plus_dm = pd.Series(np.where((up_move > down_move) & (up_move > 0), up_move, 0.0), index=df.index)
    minus_dm = pd.Series(np.where((down_move > up_move) & (down_move > 0), down_move, 0.0), index=df.index)
    atr_w = true_range(df).ewm(alpha=1 / w, adjust=False).mean()
    plus_di = 100 * plus_dm.ewm(alpha=1 / w, adjust=False).mean() / atr_w.replace(0, np.nan)
    minus_di = 100 * minus_dm.ewm(alpha=1 / w, adjust=False).mean() / atr_w.replace(0, np.nan)
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    adx_val = dx.ewm(alpha=1 / w, adjust=False).mean()
    return plus_di.fillna(0), minus_di.fillna(0), adx_val.fillna(0)


def aroon(df: pd.DataFrame, w: int = 25):
    up = df["High"].rolling(w + 1).apply(lambda x: np.argmax(x) / w * 100, raw=True)
    down = df["Low"].rolling(w + 1).apply(lambda x: np.argmin(x) / w * 100, raw=True)
    return up, down


def vortex(df: pd.DataFrame, w: int = 14):
    vm_plus = (df["High"] - df["Low"].shift(1)).abs()
    vm_minus = (df["Low"] - df["High"].shift(1)).abs()
    tr_sum = true_range(df).rolling(w).sum()
    vi_plus = vm_plus.rolling(w).sum() / tr_sum.replace(0, np.nan)
    vi_minus = vm_minus.rolling(w).sum() / tr_sum.replace(0, np.nan)
    return vi_plus, vi_minus


def trix(s: pd.Series, w: int = 15) -> pd.Series:
    triple_ema = ema(ema(ema(s, w), w), w)
    return 100 * triple_ema.pct_change()


def _wma(s: pd.Series, w: int) -> pd.Series:
    weights = np.arange(1, w + 1)
    return s.rolling(w).apply(lambda x: np.dot(x, weights) / weights.sum(), raw=True)


def hull_ma(s: pd.Series, w: int = 16) -> pd.Series:
    half = max(int(w / 2), 1)
    sqrt_w = max(int(np.sqrt(w)), 1)
    diff = 2 * _wma(s, half) - _wma(s, w)
    return _wma(diff, sqrt_w)


def kama(s: pd.Series, w: int = 10, fast: int = 2, slow: int = 30) -> pd.Series:
    change = (s - s.shift(w)).abs()
    volatility = s.diff().abs().rolling(w).sum()
    er = (change / volatility.replace(0, np.nan)).fillna(0)
    fastest, slowest = 2 / (fast + 1), 2 / (slow + 1)
    sc = ((er * (fastest - slowest) + slowest) ** 2).values

    s_arr = s.values
    out = np.full(len(s), np.nan)
    if len(s) > w:
        out[w] = s_arr[w]
        for i in range(w + 1, len(s)):
            prev = out[i - 1] if not np.isnan(out[i - 1]) else s_arr[i - 1]
            out[i] = prev + sc[i] * (s_arr[i] - prev)
    return pd.Series(out, index=s.index)


def supertrend(df: pd.DataFrame, w: int = 10, mult: float = 3.0):
    atr_val = atr(df, w)
    hl2 = (df["High"] + df["Low"]) / 2
    upper = (hl2 + mult * atr_val).values
    lower = (hl2 - mult * atr_val).values
    close = df["Close"].values
    n = len(df)
    final_upper = upper.copy()
    final_lower = lower.copy()
    st = np.zeros(n)
    direction = np.ones(n, dtype=int)

    for i in range(n):
        if i == 0 or np.isnan(upper[i - 1]):
            st[i] = upper[i] if not np.isnan(upper[i]) else close[i]
            direction[i] = 1
            continue
        if close[i - 1] <= final_upper[i - 1]:
            final_upper[i] = min(upper[i], final_upper[i - 1])
        if close[i - 1] >= final_lower[i - 1]:
            final_lower[i] = max(lower[i], final_lower[i - 1])

        if st[i - 1] == final_upper[i - 1]:
            if close[i] <= final_upper[i]:
                st[i], direction[i] = final_upper[i], -1
            else:
                st[i], direction[i] = final_lower[i], 1
        else:
            if close[i] >= final_lower[i]:
                st[i], direction[i] = final_lower[i], 1
            else:
                st[i], direction[i] = final_upper[i], -1

    return pd.Series(st, index=df.index), pd.Series(direction, index=df.index)


def parabolic_sar(df: pd.DataFrame, af_step: float = 0.02, af_max: float = 0.2):
    high, low = df["High"].values, df["Low"].values
    n = len(df)
    sar = np.zeros(n)
    trend = np.ones(n, dtype=int)
    ep = high[0]
    af = af_step
    sar[0] = low[0]

    for i in range(1, n):
        prev_sar = sar[i - 1]
        if trend[i - 1] == 1:
            cand = prev_sar + af * (ep - prev_sar)
            cand = min(cand, low[i - 1], low[i - 2] if i >= 2 else low[i - 1])
            if low[i] < cand:
                trend[i], sar[i], ep, af = -1, ep, low[i], af_step
            else:
                trend[i], sar[i] = 1, cand
                if high[i] > ep:
                    ep, af = high[i], min(af + af_step, af_max)
        else:
            cand = prev_sar + af * (ep - prev_sar)
            cand = max(cand, high[i - 1], high[i - 2] if i >= 2 else high[i - 1])
            if high[i] > cand:
                trend[i], sar[i], ep, af = 1, ep, high[i], af_step
            else:
                trend[i], sar[i] = -1, cand
                if low[i] < ep:
                    ep, af = low[i], min(af + af_step, af_max)

    return pd.Series(sar, index=df.index), pd.Series(trend, index=df.index)


def ichimoku(df: pd.DataFrame, conv: int = 9, base: int = 26, span_b: int = 52):
    conv_line = (df["High"].rolling(conv).max() + df["Low"].rolling(conv).min()) / 2
    base_line = (df["High"].rolling(base).max() + df["Low"].rolling(base).min()) / 2
    span_a = ((conv_line + base_line) / 2).shift(base)
    span_b_line = ((df["High"].rolling(span_b).max() + df["Low"].rolling(span_b).min()) / 2).shift(base)
    return conv_line, base_line, span_a, span_b_line


def linreg_slope(s: pd.Series, w: int = 20) -> pd.Series:
    idx = np.arange(w)

    def _slope(y):
        return np.polyfit(idx, y, 1)[0]

    return s.rolling(w).apply(_slope, raw=True)


def keltner(df: pd.DataFrame, w: int = 20, mult: float = 2.0):
    mid = ema(df["Close"], w)
    atr_val = atr(df, w)
    return mid, mid + mult * atr_val, mid - mult * atr_val


def vwap_rolling(df: pd.DataFrame, w: int = 20) -> pd.Series:
    tp = (df["High"] + df["Low"] + df["Close"]) / 3
    pv = tp * df["Volume"]
    return pv.rolling(w).sum() / df["Volume"].rolling(w).sum().replace(0, np.nan)


def percent_b(s: pd.Series, w: int = 20, k: float = 2.0) -> pd.Series:
    _, upper, lower = bollinger(s, w, k)
    return (s - lower) / (upper - lower).replace(0, np.nan)


def connors_rsi(df: pd.DataFrame, rsi_w: int = 3, streak_w: int = 2, rank_w: int = 100) -> pd.Series:
    close = df["Close"]
    rsi_close = rsi(close, rsi_w)

    diff = close.diff().values
    streak = np.zeros(len(close))
    for i in range(1, len(close)):
        if diff[i] > 0:
            streak[i] = streak[i - 1] + 1 if streak[i - 1] > 0 else 1
        elif diff[i] < 0:
            streak[i] = streak[i - 1] - 1 if streak[i - 1] < 0 else -1
        else:
            streak[i] = 0
    rsi_streak = rsi(pd.Series(streak, index=close.index), streak_w)

    pct_change = close.pct_change()
    pct_rank = pct_change.rolling(rank_w).apply(
        lambda x: (x < x[-1]).sum() / (len(x) - 1) * 100 if len(x) > 1 else 50, raw=True
    )

    return ((rsi_close + rsi_streak + pct_rank) / 3).fillna(50)


def ultimate_oscillator(df: pd.DataFrame, w1: int = 7, w2: int = 14, w3: int = 28) -> pd.Series:
    prev_close = df["Close"].shift(1)
    bp = df["Close"] - pd.concat([df["Low"], prev_close], axis=1).min(axis=1)
    tr = true_range(df)
    avg1 = bp.rolling(w1).sum() / tr.rolling(w1).sum().replace(0, np.nan)
    avg2 = bp.rolling(w2).sum() / tr.rolling(w2).sum().replace(0, np.nan)
    avg3 = bp.rolling(w3).sum() / tr.rolling(w3).sum().replace(0, np.nan)
    return 100 * (4 * avg1 + 2 * avg2 + avg3) / 7


def obv(df: pd.DataFrame) -> pd.Series:
    direction = np.sign(df["Close"].diff()).fillna(0)
    return (direction * df["Volume"]).cumsum()


def cmf(df: pd.DataFrame, w: int = 20) -> pd.Series:
    mfm = ((df["Close"] - df["Low"]) - (df["High"] - df["Close"])) / (df["High"] - df["Low"]).replace(0, np.nan)
    mfv = mfm * df["Volume"]
    return mfv.rolling(w).sum() / df["Volume"].rolling(w).sum().replace(0, np.nan)


def mfi(df: pd.DataFrame, w: int = 14) -> pd.Series:
    tp = (df["High"] + df["Low"] + df["Close"]) / 3
    raw_mf = tp * df["Volume"]
    tp_diff = tp.diff()
    pos_mf = raw_mf.where(tp_diff > 0, 0).rolling(w).sum()
    neg_mf = raw_mf.where(tp_diff < 0, 0).rolling(w).sum()
    mfr = pos_mf / neg_mf.replace(0, np.nan)
    return (100 - 100 / (1 + mfr)).fillna(50)


def force_index(df: pd.DataFrame, w: int = 13) -> pd.Series:
    return (df["Close"].diff() * df["Volume"]).ewm(span=w, adjust=False).mean()


def chaikin_oscillator(df: pd.DataFrame, fast: int = 3, slow: int = 10) -> pd.Series:
    mfm = ((df["Close"] - df["Low"]) - (df["High"] - df["Close"])) / (df["High"] - df["Low"]).replace(0, np.nan)
    adl = (mfm * df["Volume"]).fillna(0).cumsum()
    return ema(adl, fast) - ema(adl, slow)


def elder_ray(df: pd.DataFrame, w: int = 13):
    ema_val = ema(df["Close"], w)
    return df["High"] - ema_val, df["Low"] - ema_val


# ===========================================================================
# 3. POSITION HELPER (no look-ahead)
# ===========================================================================

def _positions(raw: pd.Series) -> pd.Series:
    """Shift by one bar so today's position only uses data through yesterday."""
    return raw.fillna(0).clip(-1, 1).shift(1).fillna(0).astype(int)


# ===========================================================================
# 4. STRATEGY LIBRARY
#    Each strategy: fn(df, **params) -> pd.Series of positions in {-1, 0, 1}
# ===========================================================================

# --- TREND ------------------------------------------------------------

def strat_ma_crossover(df, fast=10, slow=50):
    raw = np.sign(sma(df["Close"], fast) - sma(df["Close"], slow))
    return _positions(raw)


def strat_tsmom(df, lookback=63):
    raw = np.sign(df["Close"] - df["Close"].shift(lookback))
    return _positions(raw)


def strat_roc_momentum(df, lookback=20, threshold=5.0):
    roc = df["Close"].pct_change(lookback) * 100
    raw = pd.Series(np.select([roc > threshold, roc < -threshold], [1, -1], default=0), index=df.index)
    return _positions(raw)


def strat_macd_trend(df, fast=12, slow=26, signal=9):
    macd_line, signal_line, _ = macd_lines(df["Close"], fast, slow, signal)
    raw = np.sign(macd_line - signal_line)
    return _positions(raw)


def strat_donchian_breakout(df, window=20):
    upper, lower = donchian(df, window)
    raw = pd.Series(
        np.select([df["Close"] > upper.shift(1), df["Close"] < lower.shift(1)], [1, -1], default=np.nan),
        index=df.index,
    ).ffill()
    return _positions(raw)


def strat_bollinger_breakout(df, window=20, k=2.0):
    _, upper, lower = bollinger(df["Close"], window, k)
    raw = pd.Series(np.select([df["Close"] > upper, df["Close"] < lower], [1, -1], default=0), index=df.index)
    return _positions(raw)


def strat_supertrend(df, window=10, mult=3.0):
    _, direction = supertrend(df, window, mult)
    return _positions(direction)


def strat_parabolic_sar(df, af_step=0.02, af_max=0.2):
    _, direction = parabolic_sar(df, af_step, af_max)
    return _positions(direction)


def strat_adx_trend(df, window=14, threshold=25.0):
    plus_di, minus_di, adx_val = adx(df, window)
    raw = pd.Series(
        np.select(
            [(plus_di > minus_di) & (adx_val > threshold), (minus_di > plus_di) & (adx_val > threshold)],
            [1, -1], default=0,
        ),
        index=df.index,
    )
    return _positions(raw)


def strat_ichimoku(df, conv=9, base=26, span_b=52):
    conv_line, base_line, span_a, span_b_line = ichimoku(df, conv, base, span_b)
    cloud_top = pd.concat([span_a, span_b_line], axis=1).max(axis=1)
    cloud_bottom = pd.concat([span_a, span_b_line], axis=1).min(axis=1)
    raw = pd.Series(
        np.select(
            [(df["Close"] > cloud_top) & (conv_line > base_line),
             (df["Close"] < cloud_bottom) & (conv_line < base_line)],
            [1, -1], default=0,
        ),
        index=df.index,
    )
    return _positions(raw)


def strat_linreg_slope(df, window=20):
    raw = np.sign(linreg_slope(df["Close"], window))
    return _positions(raw)


def strat_aroon(df, window=25):
    up, down = aroon(df, window)
    raw = np.sign(up - down)
    return _positions(raw)


def strat_vortex(df, window=14):
    vi_plus, vi_minus = vortex(df, window)
    raw = np.sign(vi_plus - vi_minus)
    return _positions(raw)


def strat_trix(df, window=15):
    raw = np.sign(trix(df["Close"], window))
    return _positions(raw)


def strat_hull_ma(df, window=16):
    h = hull_ma(df["Close"], window)
    raw = np.sign(df["Close"] - h)
    return _positions(raw)


def strat_kama(df, window=10):
    k = kama(df["Close"], window)
    raw = np.sign(df["Close"] - k)
    return _positions(raw)


def strat_turtle(df, entry=20, exit=10):
    entry_high = df["High"].rolling(entry).max().shift(1)
    entry_low = df["Low"].rolling(entry).min().shift(1)
    exit_high = df["High"].rolling(exit).max().shift(1)
    exit_low = df["Low"].rolling(exit).min().shift(1)

    raw = pd.Series(index=df.index, dtype=float)
    close = df["Close"]
    long_entry = close > entry_high
    short_entry = close < entry_low
    long_exit = close < exit_low
    short_exit = close > exit_high

    state = np.zeros(len(df))
    le, se, lx, sx = long_entry.values, short_entry.values, long_exit.values, short_exit.values
    for i in range(len(df)):
        prev = state[i - 1] if i > 0 else 0
        if prev >= 0 and le[i]:
            state[i] = 1
        elif prev <= 0 and se[i]:
            state[i] = -1
        elif prev == 1 and lx[i]:
            state[i] = 0
        elif prev == -1 and sx[i]:
            state[i] = 0
        else:
            state[i] = prev
    raw = pd.Series(state, index=df.index)
    return _positions(raw)


def strat_dual_momentum(df, lookback=126, sma_window=200):
    mom = df["Close"].pct_change(lookback)
    trend_ok_long = df["Close"] > sma(df["Close"], sma_window)
    trend_ok_short = df["Close"] < sma(df["Close"], sma_window)
    raw = pd.Series(
        np.select([(mom > 0) & trend_ok_long, (mom < 0) & trend_ok_short], [1, -1], default=0),
        index=df.index,
    )
    return _positions(raw)


def strat_elder_ray(df, window=13):
    bull, bear = elder_ray(df, window)
    trend_up = df["Close"] > ema(df["Close"], window)
    trend_down = df["Close"] < ema(df["Close"], window)
    raw = pd.Series(
        np.select([(bull > 0) & trend_up, (bear < 0) & trend_down], [1, -1], default=0),
        index=df.index,
    )
    return _positions(raw)


# --- MEAN REVERSION -----------------------------------------------------

def strat_rsi_revert(df, window=14, low_th=30, high_th=70):
    r = rsi(df["Close"], window)
    raw = pd.Series(np.select([r < low_th, r > high_th], [1, -1], default=0), index=df.index)
    return _positions(raw)


def strat_bollinger_revert(df, window=20, k=2.0):
    _, upper, lower = bollinger(df["Close"], window, k)
    raw = pd.Series(np.select([df["Close"] < lower, df["Close"] > upper], [1, -1], default=0), index=df.index)
    return _positions(raw)


def strat_zscore_revert(df, window=20, threshold=2.0):
    z = (df["Close"] - sma(df["Close"], window)) / stdev(df["Close"], window)
    raw = pd.Series(np.select([z < -threshold, z > threshold], [1, -1], default=0), index=df.index)
    return _positions(raw)


def strat_stochastic_revert(df, k_window=14, d_window=3, low_th=20, high_th=80):
    pct_k, _ = stochastic(df, k_window, d_window)
    raw = pd.Series(np.select([pct_k < low_th, pct_k > high_th], [1, -1], default=0), index=df.index)
    return _positions(raw)


def strat_cci_revert(df, window=20, threshold=100.0):
    c = cci(df, window)
    raw = pd.Series(np.select([c < -threshold, c > threshold], [1, -1], default=0), index=df.index)
    return _positions(raw)


def strat_williams_r_revert(df, window=14, low_th=-80, high_th=-20):
    wr = williams_r(df, window)
    raw = pd.Series(np.select([wr < low_th, wr > high_th], [1, -1], default=0), index=df.index)
    return _positions(raw)


def strat_keltner_revert(df, window=20, mult=2.0):
    _, upper, lower = keltner(df, window, mult)
    raw = pd.Series(np.select([df["Close"] < lower, df["Close"] > upper], [1, -1], default=0), index=df.index)
    return _positions(raw)


def strat_vwap_revert(df, window=20, threshold=0.02):
    v = vwap_rolling(df, window)
    dev = (df["Close"] - v) / v
    raw = pd.Series(np.select([dev < -threshold, dev > threshold], [1, -1], default=0), index=df.index)
    return _positions(raw)


def strat_percent_b_revert(df, window=20, low_th=0.05, high_th=0.95):
    pb = percent_b(df["Close"], window, k=2.0)
    raw = pd.Series(np.select([pb < low_th, pb > high_th], [1, -1], default=0), index=df.index)
    return _positions(raw)


def strat_connors_rsi_revert(df, rank_w=100, low_th=10, high_th=90):
    crsi = connors_rsi(df, rsi_w=3, streak_w=2, rank_w=rank_w)
    raw = pd.Series(np.select([crsi < low_th, crsi > high_th], [1, -1], default=0), index=df.index)
    return _positions(raw)


def strat_ultimate_oscillator_revert(df, low_th=30, high_th=70):
    uo = ultimate_oscillator(df, 7, 14, 28)
    raw = pd.Series(np.select([uo < low_th, uo > high_th], [1, -1], default=0), index=df.index)
    return _positions(raw)


def strat_gap_fade(df, threshold=0.02):
    prev_close = df["Close"].shift(1)
    gap = (df["Open"] - prev_close) / prev_close
    raw = pd.Series(np.select([gap < -threshold, gap > threshold], [1, -1], default=0), index=df.index)
    return _positions(raw)


# --- VOLUME ---------------------------------------------------------------

def strat_obv_trend(df, window=20):
    o = obv(df)
    raw = np.sign(o - o.rolling(window).mean())
    return _positions(raw)


def strat_cmf(df, window=20, threshold=0.05):
    c = cmf(df, window)
    raw = pd.Series(np.select([c > threshold, c < -threshold], [1, -1], default=0), index=df.index)
    return _positions(raw)


def strat_mfi(df, window=14, low_th=20, high_th=80):
    m = mfi(df, window)
    raw = pd.Series(np.select([m < low_th, m > high_th], [1, -1], default=0), index=df.index)
    return _positions(raw)


def strat_volume_surge(df, window=20, mult=2.0):
    vol_avg = df["Volume"].rolling(window).mean()
    surge = df["Volume"] > mult * vol_avg
    price_dir = np.sign(df["Close"].diff())
    raw = pd.Series(np.where(surge, price_dir, 0), index=df.index)
    return _positions(raw)


def strat_force_index(df, window=13):
    fi = force_index(df, window)
    raw = np.sign(fi)
    return _positions(raw)


def strat_chaikin_oscillator(df, fast=3, slow=10):
    osc = chaikin_oscillator(df, fast, slow)
    raw = np.sign(osc)
    return _positions(raw)


# --- VOLATILITY -------------------------------------------------------

def strat_atr_breakout(df, window=20, mult=2.0):
    mid = sma(df["Close"], window)
    a = atr(df, window)
    raw = pd.Series(
        np.select([df["Close"] > mid + mult * a, df["Close"] < mid - mult * a], [1, -1], default=0),
        index=df.index,
    )
    return _positions(raw)


def strat_volatility_breakout(df, mult=0.7):
    prior_range = (df["High"] - df["Low"]).shift(1)
    upper = df["Open"] + mult * prior_range
    lower = df["Open"] - mult * prior_range
    raw = pd.Series(np.select([df["Close"] > upper, df["Close"] < lower], [1, -1], default=0), index=df.index)
    return _positions(raw)


def strat_squeeze_breakout(df, bb_window=20, bb_k=2.0, kc_window=20, kc_mult=2.0):
    _, bb_upper, bb_lower = bollinger(df["Close"], bb_window, bb_k)
    _, kc_upper, kc_lower = keltner(df, kc_window, kc_mult)
    squeeze_on = (bb_upper < kc_upper) & (bb_lower > kc_lower)
    release = squeeze_on.shift(1) & ~squeeze_on
    direction = np.sign(df["Close"] - sma(df["Close"], bb_window))
    raw = pd.Series(np.where(release, direction, np.nan), index=df.index).ffill().fillna(0)
    return _positions(raw)


# --- PATTERN ------------------------------------------------------------

def strat_engulfing(df):
    o, c = df["Open"], df["Close"]
    prev_o, prev_c = o.shift(1), c.shift(1)
    bullish = (prev_c < prev_o) & (c > o) & (c >= prev_o) & (o <= prev_c)
    bearish = (prev_c > prev_o) & (c < o) & (c <= prev_o) & (o >= prev_c)
    raw = pd.Series(np.select([bullish, bearish], [1, -1], default=0), index=df.index)
    return _positions(raw)


def strat_three_bar_reversal(df):
    c = df["Close"]
    bullish = (c.shift(2) > c.shift(1)) & (c.shift(1) > c.shift(2).shift(1)) & (c > c.shift(1)) & (c > c.shift(2))
    bearish = (c.shift(2) < c.shift(1)) & (c.shift(1) < c.shift(2).shift(1)) & (c < c.shift(1)) & (c < c.shift(2))
    raw = pd.Series(np.select([bullish, bearish], [1, -1], default=0), index=df.index)
    return _positions(raw)


def strat_higher_highs_lows(df, window=20):
    h, l = df["High"], df["Low"]
    hh = h.diff().rolling(window).apply(lambda x: np.all(x > 0), raw=True).fillna(0)
    hl = l.diff().rolling(window).apply(lambda x: np.all(x > 0), raw=True).fillna(0)
    lh = h.diff().rolling(window).apply(lambda x: np.all(x < 0), raw=True).fillna(0)
    ll = l.diff().rolling(window).apply(lambda x: np.all(x < 0), raw=True).fillna(0)
    uptrend = (hh > 0) & (hl > 0)
    downtrend = (lh > 0) & (ll > 0)
    raw = pd.Series(np.select([uptrend, downtrend], [1, -1], default=0), index=df.index)
    return _positions(raw)


def strat_pivot_bounce(df, threshold=0.005):
    prev = df.shift(1)
    pivot = (prev["High"] + prev["Low"] + prev["Close"]) / 3
    support = 2 * pivot - prev["High"]
    resistance = 2 * pivot - prev["Low"]
    near_support = (df["Low"] <= support * (1 + threshold)) & (df["Close"] > support)
    near_resistance = (df["High"] >= resistance * (1 - threshold)) & (df["Close"] < resistance)
    raw = pd.Series(np.select([near_support, near_resistance], [1, -1], default=0), index=df.index)
    return _positions(raw)


# --- COMPOSITE ----------------------------------------------------------

def strat_macd_rsi_confirm(df, macd_fast=12, macd_slow=26, macd_signal=9, rsi_window=14):
    macd_line, signal_line, _ = macd_lines(df["Close"], macd_fast, macd_slow, macd_signal)
    r = rsi(df["Close"], rsi_window)
    raw = pd.Series(
        np.select([(macd_line > signal_line) & (r > 50), (macd_line < signal_line) & (r < 50)], [1, -1], default=0),
        index=df.index,
    )
    return _positions(raw)


def strat_triple_screen(df, tide_window=200, wave_fast=12, wave_slow=26, rsi_window=14, rsi_low=30, rsi_high=70):
    tide_up = df["Close"] > sma(df["Close"], tide_window)
    tide_down = df["Close"] < sma(df["Close"], tide_window)
    macd_line, signal_line, _ = macd_lines(df["Close"], wave_fast, wave_slow, 9)
    wave_bull = macd_line > signal_line
    wave_bear = macd_line < signal_line
    r = rsi(df["Close"], rsi_window)
    raw = pd.Series(
        np.select(
            [tide_up & wave_bull & (r < rsi_high), tide_down & wave_bear & (r > rsi_low)],
            [1, -1], default=0,
        ),
        index=df.index,
    )
    return _positions(raw)


def strat_chandelier(df, window=22, mult=3.0):
    a = atr(df, window)
    highest_close = df["High"].rolling(window).max()
    lowest_close = df["Low"].rolling(window).min()
    long_stop = highest_close - mult * a
    short_stop = lowest_close + mult * a

    close = df["Close"].values
    ls, ss = long_stop.values, short_stop.values
    state = np.zeros(len(df))
    for i in range(1, len(df)):
        prev = state[i - 1]
        if np.isnan(ls[i]) or np.isnan(ss[i]):
            state[i] = prev
            continue
        if close[i] > ss[i] and prev <= 0:
            state[i] = 1 if close[i] > ls[i] else 0
        elif close[i] < ls[i] and prev >= 0:
            state[i] = -1 if close[i] < ss[i] else 0
        elif prev == 1 and close[i] < ls[i]:
            state[i] = 0
        elif prev == -1 and close[i] > ss[i]:
            state[i] = 0
        else:
            state[i] = prev
    raw = pd.Series(state, index=df.index)
    return _positions(raw)


# ===========================================================================
# 5. PARAMETER GRID / CONFIG BUILDER
# ===========================================================================

def _grid(name_prefix: str, func: Callable, category: str, param_grid: dict) -> list[tuple]:
    """Expand a dict of {param: [values]} into the full cartesian product of configs."""
    configs = []
    keys = list(param_grid.keys())
    for combo in itertools.product(*param_grid.values()):
        params = dict(zip(keys, combo))
        suffix = "_".join(f"{k}{v}" for k, v in params.items())
        configs.append((f"{name_prefix}_{suffix}", func, params, category))
    return configs


def _manual(name_prefix: str, func: Callable, category: str, param_dicts: list[dict]) -> list[tuple]:
    """For families whose valid combos aren't a full cartesian product (e.g. matched pairs)."""
    configs = []
    for params in param_dicts:
        suffix = "_".join(f"{k}{v}" for k, v in params.items())
        configs.append((f"{name_prefix}_{suffix}", func, params, category))
    return configs


def build_configs() -> list[tuple[str, Callable, dict, str]]:
    """Return the full list of (name, function, params, category) strategy configs."""
    configs: list[tuple] = []

    # ---- TREND ----
    configs += _grid("ma_crossover", strat_ma_crossover, "trend",
                      {"fast": [5, 10, 20], "slow": [50, 100, 200]})
    configs += _grid("tsmom", strat_tsmom, "trend",
                      {"lookback": [21, 63, 126, 252]})
    configs += _grid("roc_momentum", strat_roc_momentum, "trend",
                      {"lookback": [10, 20, 60], "threshold": [0.0, 5.0, 10.0]})
    configs += _manual("macd_trend", strat_macd_trend, "trend", [
        {"fast": 12, "slow": 26, "signal": 9},
        {"fast": 5, "slow": 35, "signal": 5},
        {"fast": 8, "slow": 17, "signal": 9},
        {"fast": 19, "slow": 39, "signal": 9},
    ])
    configs += _grid("donchian_breakout", strat_donchian_breakout, "trend",
                      {"window": [10, 20, 55, 100]})
    configs += _grid("bollinger_breakout", strat_bollinger_breakout, "trend",
                      {"window": [10, 20, 50], "k": [1.5, 2.0, 2.5]})
    configs += _grid("supertrend", strat_supertrend, "trend",
                      {"window": [7, 10, 14], "mult": [2.0, 3.0, 4.0]})
    configs += _grid("parabolic_sar", strat_parabolic_sar, "trend",
                      {"af_step": [0.01, 0.02, 0.03], "af_max": [0.2, 0.3]})
    configs += _grid("adx_trend", strat_adx_trend, "trend",
                      {"window": [14, 21], "threshold": [20.0, 25.0, 30.0]})
    configs += _manual("ichimoku", strat_ichimoku, "trend", [
        {"conv": 9, "base": 26, "span_b": 52},
        {"conv": 7, "base": 22, "span_b": 44},
        {"conv": 10, "base": 30, "span_b": 60},
    ])
    configs += _grid("linreg_slope", strat_linreg_slope, "trend",
                      {"window": [10, 20, 50, 100]})
    configs += _grid("aroon", strat_aroon, "trend",
                      {"window": [14, 25, 50]})
    configs += _grid("vortex", strat_vortex, "trend",
                      {"window": [14, 21, 28]})
    configs += _grid("trix", strat_trix, "trend",
                      {"window": [9, 15, 21]})
    configs += _grid("hull_ma", strat_hull_ma, "trend",
                      {"window": [9, 16, 25, 49]})
    configs += _grid("kama", strat_kama, "trend",
                      {"window": [10, 20, 30]})
    configs += _manual("turtle", strat_turtle, "trend", [
        {"entry": 20, "exit": 10},
        {"entry": 55, "exit": 20},
        {"entry": 40, "exit": 15},
    ])
    configs += _grid("dual_momentum", strat_dual_momentum, "trend",
                      {"lookback": [63, 126, 252], "sma_window": [100, 200]})
    configs += _grid("elder_ray", strat_elder_ray, "trend",
                      {"window": [13, 21, 34]})

    # ---- MEAN REVERSION ----
    configs += _grid("rsi_revert", strat_rsi_revert, "meanrev",
                      {"window": [7, 14, 21], "low_th": [20, 30], "high_th": [70, 80]})
    configs += _grid("bollinger_revert", strat_bollinger_revert, "meanrev",
                      {"window": [10, 20, 50], "k": [1.5, 2.0, 2.5]})
    configs += _grid("zscore_revert", strat_zscore_revert, "meanrev",
                      {"window": [10, 20, 50], "threshold": [1.0, 1.5, 2.0]})
    configs += _grid("stochastic_revert", strat_stochastic_revert, "meanrev",
                      {"k_window": [14, 21], "d_window": [3, 5], "low_th": [20], "high_th": [80]})
    configs += _grid("cci_revert", strat_cci_revert, "meanrev",
                      {"window": [14, 20, 30], "threshold": [100.0, 150.0, 200.0]})
    configs += _grid("williams_r_revert", strat_williams_r_revert, "meanrev",
                      {"window": [14, 21], "low_th": [-80, -90], "high_th": [-20, -10]})
    configs += _grid("keltner_revert", strat_keltner_revert, "meanrev",
                      {"window": [10, 20], "mult": [1.5, 2.0, 2.5]})
    configs += _grid("vwap_revert", strat_vwap_revert, "meanrev",
                      {"window": [10, 20, 50], "threshold": [0.01, 0.02, 0.03]})
    configs += _grid("percent_b_revert", strat_percent_b_revert, "meanrev",
                      {"window": [10, 20], "low_th": [0.0, 0.1], "high_th": [0.9, 1.0]})
    configs += _grid("connors_rsi_revert", strat_connors_rsi_revert, "meanrev",
                      {"rank_w": [50, 100], "low_th": [10, 20], "high_th": [80, 90]})
    configs += _grid("ultimate_oscillator_revert", strat_ultimate_oscillator_revert, "meanrev",
                      {"low_th": [25, 30], "high_th": [70, 75]})
    configs += _grid("gap_fade", strat_gap_fade, "meanrev",
                      {"threshold": [0.01, 0.02, 0.03]})

    # ---- VOLUME ----
    configs += _grid("obv_trend", strat_obv_trend, "volume",
                      {"window": [10, 20, 50]})
    configs += _grid("cmf", strat_cmf, "volume",
                      {"window": [10, 20], "threshold": [0.05, 0.1]})
    configs += _grid("mfi", strat_mfi, "volume",
                      {"window": [14, 21, 28], "low_th": [20, 30], "high_th": [70, 80]})
    configs += _grid("volume_surge", strat_volume_surge, "volume",
                      {"window": [10, 20, 30], "mult": [1.5, 2.0, 3.0]})
    configs += _grid("force_index", strat_force_index, "volume",
                      {"window": [13, 20, 50]})
    configs += _manual("chaikin_oscillator", strat_chaikin_oscillator, "volume", [
        {"fast": 3, "slow": 10},
        {"fast": 5, "slow": 15},
        {"fast": 3, "slow": 20},
        {"fast": 10, "slow": 20},
    ])

    # ---- VOLATILITY ----
    configs += _grid("atr_breakout", strat_atr_breakout, "volatility",
                      {"window": [10, 20, 30], "mult": [1.5, 2.0, 2.5, 3.0]})
    configs += _grid("volatility_breakout", strat_volatility_breakout, "volatility",
                      {"mult": [0.3, 0.5, 0.7, 1.0, 1.5]})
    configs += _grid("squeeze_breakout", strat_squeeze_breakout, "volatility",
                      {"bb_k": [1.5, 2.0, 2.5], "kc_mult": [1.5, 2.0, 2.5]})

    # ---- PATTERN ----
    configs += _manual("engulfing", strat_engulfing, "pattern", [{}])
    configs += _manual("three_bar_reversal", strat_three_bar_reversal, "pattern", [{}])
    configs += _grid("higher_highs_lows", strat_higher_highs_lows, "pattern",
                      {"window": [5, 10, 20, 50, 100]})
    configs += _grid("pivot_bounce", strat_pivot_bounce, "pattern",
                      {"threshold": [0.002, 0.005, 0.01, 0.015]})

    # ---- COMPOSITE ----
    configs += _grid("macd_rsi_confirm", strat_macd_rsi_confirm, "composite",
                      {"macd_fast": [12], "macd_slow": [26], "macd_signal": [9], "rsi_window": [10, 14, 21]}) \
        + _grid("macd_rsi_confirm", strat_macd_rsi_confirm, "composite",
                {"macd_fast": [5], "macd_slow": [35], "macd_signal": [5], "rsi_window": [10, 14, 21]})
    configs += _grid("triple_screen", strat_triple_screen, "composite",
                      {"tide_window": [100, 150, 200], "wave_fast": [12], "wave_slow": [26]}) \
        + _grid("triple_screen", strat_triple_screen, "composite",
                {"tide_window": [100, 150, 200], "wave_fast": [5], "wave_slow": [35]})
    configs += _grid("chandelier", strat_chandelier, "composite",
                      {"window": [10, 20, 22], "mult": [2.0, 2.5, 3.0]})

    return configs


# ===========================================================================
# 6. SELF-CHECK (sanity run against real data, one config per family)
# ===========================================================================

def _family_prefix(name: str) -> str:
    return name.rsplit("_", 1)[0] if "_" in name else name


def self_check(data: dict[str, pd.DataFrame], configs: list[tuple]) -> None:
    """Run the first config of every distinct strategy function once, to catch bugs early."""
    if not data:
        print("No data available, skipping self-check.")
        return
    sample_ticker = max(data, key=lambda t: len(data[t]))
    df = data[sample_ticker]

    seen_funcs = set()
    failures = []
    checked = 0
    for name, func, params, category in configs:
        if func in seen_funcs:
            continue
        seen_funcs.add(func)
        checked += 1
        try:
            pos = func(df, **params)
            assert isinstance(pos, pd.Series)
            assert set(pos.unique()).issubset({-1, 0, 1})
            assert len(pos) == len(df)
        except Exception as exc:
            failures.append((func.__name__, str(exc)))

    print(f"\nSelf-check on {sample_ticker} ({len(df)} bars): {checked} distinct strategy functions tested.")
    if failures:
        print(f"  {len(failures)} FAILURES:")
        for fn_name, err in failures:
            print(f"    - {fn_name}: {err}")
    else:
        print("  All strategy functions ran cleanly with no look-ahead-safe {-1,0,1} output.")


# ===========================================================================
# 7. MAIN
# ===========================================================================

if __name__ == "__main__":
    print("=" * 70)
    print("LAYER 1: DATA DOWNLOAD")
    print("=" * 70)
    data = download_data()

    print("\n" + "=" * 70)
    print("LAYER 1: STRATEGY CONFIG GRID")
    print("=" * 70)
    configs = build_configs()

    by_category: dict[str, int] = {}
    for _, _, _, category in configs:
        by_category[category] = by_category.get(category, 0) + 1

    for category, count in sorted(by_category.items()):
        print(f"  {category:12s}: {count:4d} configs")

    print(f"\nTotal strategy configs: {len(configs)}")
    if data:
        print(f"Total assets: {len(data)}")
        print(f"Total backtests (configs x assets): {len(configs) * len(data)}")

    print("\n" + "=" * 70)
    print("LAYER 1: SELF-CHECK")
    print("=" * 70)
    self_check(data, configs)
