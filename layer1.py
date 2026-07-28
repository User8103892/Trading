"""
Layer 1: Data acquisition + strategy library for the strategy testing system.

Downloads daily OHLCV for a basket of liquid assets via yfinance, and
implements a broad library of retail-recognizable trading strategies.
Every strategy function has the signature

    strategy(df: pd.DataFrame, **params) -> pd.Series

where `df` has columns Open/High/Low/Close/Volume and the returned Series
is a daily position in {-1, 0, 1} (short/flat/long), shifted by one bar so
today's position only ever depends on data available through yesterday's
close (no look-ahead).

Importable by later layers:
    from layer1 import ASSETS, download_data, build_configs
"""

from __future__ import annotations

import itertools
import warnings

import numpy as np
import pandas as pd
import yfinance as yf

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Universe / date range
# ---------------------------------------------------------------------------

START_DATE = "2010-01-01"
END_DATE = "2025-01-01"
MIN_BARS = 500

ASSETS = [
    # index ETFs
    "SPY", "QQQ", "IWM", "DIA",
    # sector ETFs
    "XLK", "XLF", "XLE", "XLV", "XLI", "XLU", "XLY", "XLP",
    # commodities / rates / intl
    "GLD", "USO", "TLT", "HYG", "EFA", "EEM", "EWZ",
    # crypto
    "BTC-USD", "ETH-USD",
    # large caps
    "AAPL", "MSFT", "NVDA", "TSLA", "AMZN", "GOOGL", "META", "JPM",
]

OHLCV_COLS = ["Open", "High", "Low", "Close", "Volume"]


# ---------------------------------------------------------------------------
# Data download
# ---------------------------------------------------------------------------

def download_data(
    tickers: list[str] = ASSETS,
    start: str = START_DATE,
    end: str = END_DATE,
    min_bars: int = MIN_BARS,
) -> dict[str, pd.DataFrame]:
    """Download daily OHLCV bars per ticker, dropping any with too few bars."""
    data: dict[str, pd.DataFrame] = {}
    for ticker in tickers:
        try:
            df = yf.download(
                ticker, start=start, end=end, auto_adjust=True, progress=False
            )
        except Exception as exc:  # noqa: BLE001 - report and continue
            print(f"  {ticker}: download failed ({exc})")
            continue

        if df is None or df.empty:
            print(f"  {ticker}: no data returned")
            continue

        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)

        missing = [c for c in OHLCV_COLS if c not in df.columns]
        if missing:
            print(f"  {ticker}: missing columns {missing}, skipping")
            continue

        df = df[OHLCV_COLS].dropna()
        df.index = pd.to_datetime(df.index)

        if len(df) < min_bars:
            print(f"  {ticker}: skipped ({len(df)} bars < {min_bars})")
            continue

        data[ticker] = df
        print(f"  {ticker}: {len(df)} bars ({df.index[0].date()} -> {df.index[-1].date()})")

    return data


# ---------------------------------------------------------------------------
# No-look-ahead helper
# ---------------------------------------------------------------------------

def _clean_pos(pos: pd.Series) -> pd.Series:
    """Shift a raw signal by one bar and coerce it to integers in {-1, 0, 1}."""
    pos = pos.shift(1).fillna(0)
    pos = pos.clip(-1, 1)
    return pos.astype(int)


# ---------------------------------------------------------------------------
# Indicator helpers
# ---------------------------------------------------------------------------

def sma(s: pd.Series, n: int) -> pd.Series:
    return s.rolling(n).mean()


def ema(s: pd.Series, n: int) -> pd.Series:
    return s.ewm(span=n, adjust=False).mean()


def true_range(df: pd.DataFrame) -> pd.Series:
    hl = df["High"] - df["Low"]
    hc = (df["High"] - df["Close"].shift()).abs()
    lc = (df["Low"] - df["Close"].shift()).abs()
    return pd.concat([hl, hc, lc], axis=1).max(axis=1)


def atr(df: pd.DataFrame, n: int = 14) -> pd.Series:
    return true_range(df).ewm(alpha=1 / n, adjust=False).mean()


def rsi(close: pd.Series, n: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / n, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / n, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def bollinger(close: pd.Series, n: int = 20, k: float = 2.0):
    mid = sma(close, n)
    sd = close.rolling(n).std()
    return mid, mid + k * sd, mid - k * sd


def donchian(df: pd.DataFrame, n: int = 20):
    return df["High"].rolling(n).max(), df["Low"].rolling(n).min()


def stochastic(df: pd.DataFrame, k: int = 14, d: int = 3):
    low_k = df["Low"].rolling(k).min()
    high_k = df["High"].rolling(k).max()
    pct_k = 100 * (df["Close"] - low_k) / (high_k - low_k)
    pct_d = pct_k.rolling(d).mean()
    return pct_k, pct_d


def cci(df: pd.DataFrame, n: int = 20) -> pd.Series:
    tp = (df["High"] + df["Low"] + df["Close"]) / 3
    sma_tp = tp.rolling(n).mean()
    mad = tp.rolling(n).apply(lambda x: np.mean(np.abs(x - x.mean())), raw=True)
    return (tp - sma_tp) / (0.015 * mad.replace(0, np.nan))


def williams_r(df: pd.DataFrame, n: int = 14) -> pd.Series:
    hh = df["High"].rolling(n).max()
    ll = df["Low"].rolling(n).min()
    return -100 * (hh - df["Close"]) / (hh - ll)


def mfi(df: pd.DataFrame, n: int = 14) -> pd.Series:
    tp = (df["High"] + df["Low"] + df["Close"]) / 3
    rmf = tp * df["Volume"]
    pos_flow = rmf.where(tp > tp.shift(), 0.0)
    neg_flow = rmf.where(tp < tp.shift(), 0.0)
    pos_sum = pos_flow.rolling(n).sum()
    neg_sum = neg_flow.rolling(n).sum()
    money_ratio = pos_sum / neg_sum.replace(0, np.nan)
    return 100 - (100 / (1 + money_ratio))


def obv(df: pd.DataFrame) -> pd.Series:
    direction = np.sign(df["Close"].diff()).fillna(0)
    return (direction * df["Volume"]).cumsum()


def ad_line(df: pd.DataFrame) -> pd.Series:
    mfm = ((df["Close"] - df["Low"]) - (df["High"] - df["Close"])) / (
        df["High"] - df["Low"]
    ).replace(0, np.nan)
    mfv = (mfm * df["Volume"]).fillna(0)
    return mfv.cumsum()


def cmf(df: pd.DataFrame, n: int = 20) -> pd.Series:
    mfm = ((df["Close"] - df["Low"]) - (df["High"] - df["Close"])) / (
        df["High"] - df["Low"]
    ).replace(0, np.nan)
    mfv = mfm * df["Volume"]
    return mfv.rolling(n).sum() / df["Volume"].rolling(n).sum()


def adx(df: pd.DataFrame, n: int = 14):
    up_move = df["High"].diff()
    down_move = -df["Low"].diff()
    plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)
    tr = true_range(df)
    atr_n = tr.ewm(alpha=1 / n, adjust=False).mean()
    plus_di = 100 * pd.Series(plus_dm, index=df.index).ewm(alpha=1 / n, adjust=False).mean() / atr_n
    minus_di = 100 * pd.Series(minus_dm, index=df.index).ewm(alpha=1 / n, adjust=False).mean() / atr_n
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    adx_val = dx.ewm(alpha=1 / n, adjust=False).mean()
    return plus_di, minus_di, adx_val


def supertrend(df: pd.DataFrame, n: int = 10, mult: float = 3.0) -> pd.Series:
    atr_n = atr(df, n)
    hl2 = (df["High"] + df["Low"]) / 2
    upper_basic = hl2 + mult * atr_n
    lower_basic = hl2 - mult * atr_n
    upper = upper_basic.copy()
    lower = lower_basic.copy()
    close = df["Close"]

    for i in range(1, len(df)):
        if close.iloc[i - 1] > upper.iloc[i - 1]:
            upper.iloc[i] = upper_basic.iloc[i]
        else:
            upper.iloc[i] = min(upper_basic.iloc[i], upper.iloc[i - 1])
        if close.iloc[i - 1] < lower.iloc[i - 1]:
            lower.iloc[i] = lower_basic.iloc[i]
        else:
            lower.iloc[i] = max(lower_basic.iloc[i], lower.iloc[i - 1])

    trend = pd.Series(1, index=df.index)
    for i in range(1, len(df)):
        if close.iloc[i] > upper.iloc[i - 1]:
            trend.iloc[i] = 1
        elif close.iloc[i] < lower.iloc[i - 1]:
            trend.iloc[i] = -1
        else:
            trend.iloc[i] = trend.iloc[i - 1]
    return trend


def psar(df: pd.DataFrame, step: float = 0.02, max_step: float = 0.2) -> pd.Series:
    high, low, close = df["High"], df["Low"], df["Close"]
    n = len(df)
    sar = close.copy()
    trend = pd.Series(1, index=df.index)

    bull = True
    af = step
    ep = low.iloc[0]
    hp = high.iloc[0]
    lp = low.iloc[0]
    sar.iloc[0] = close.iloc[0]

    for i in range(1, n):
        prev_sar = sar.iloc[i - 1]
        cur_sar = prev_sar + af * (ep - prev_sar)
        if bull:
            cur_sar = min(cur_sar, low.iloc[i - 1], low.iloc[i - 2] if i >= 2 else low.iloc[i - 1])
        else:
            cur_sar = max(cur_sar, high.iloc[i - 1], high.iloc[i - 2] if i >= 2 else high.iloc[i - 1])

        reverse = False
        if bull and low.iloc[i] < cur_sar:
            bull, reverse = False, True
            cur_sar = hp
            lp = low.iloc[i]
            af = step
            ep = low.iloc[i]
        elif not bull and high.iloc[i] > cur_sar:
            bull, reverse = True, True
            cur_sar = lp
            hp = high.iloc[i]
            af = step
            ep = high.iloc[i]

        if not reverse:
            if bull:
                if high.iloc[i] > hp:
                    hp = high.iloc[i]
                    af = min(af + step, max_step)
                ep = hp
            else:
                if low.iloc[i] < lp:
                    lp = low.iloc[i]
                    af = min(af + step, max_step)
                ep = lp

        sar.iloc[i] = cur_sar
        trend.iloc[i] = 1 if bull else -1

    return trend


def ichimoku(df: pd.DataFrame, conv: int = 9, base: int = 26, span_b: int = 52):
    conv_line = (df["High"].rolling(conv).max() + df["Low"].rolling(conv).min()) / 2
    base_line = (df["High"].rolling(base).max() + df["Low"].rolling(base).min()) / 2
    span_a = ((conv_line + base_line) / 2).shift(base)
    span_b_line = ((df["High"].rolling(span_b).max() + df["Low"].rolling(span_b).min()) / 2).shift(base)
    return conv_line, base_line, span_a, span_b_line


def linreg_slope(close: pd.Series, n: int = 20) -> pd.Series:
    def _slope(y):
        if np.any(np.isnan(y)):
            return np.nan
        return np.polyfit(np.arange(len(y)), y, 1)[0]

    return close.rolling(n).apply(_slope, raw=True)


def aroon(df: pd.DataFrame, n: int = 25):
    up = df["High"].rolling(n + 1).apply(lambda x: (np.argmax(x) / n) * 100, raw=True)
    down = df["Low"].rolling(n + 1).apply(lambda x: (np.argmin(x) / n) * 100, raw=True)
    return up, down


def vortex(df: pd.DataFrame, n: int = 14):
    tr = true_range(df)
    vm_plus = (df["High"] - df["Low"].shift()).abs()
    vm_minus = (df["Low"] - df["High"].shift()).abs()
    vi_plus = vm_plus.rolling(n).sum() / tr.rolling(n).sum()
    vi_minus = vm_minus.rolling(n).sum() / tr.rolling(n).sum()
    return vi_plus, vi_minus


def trix(close: pd.Series, n: int = 15) -> pd.Series:
    triple_ema = ema(ema(ema(close, n), n), n)
    return 100 * triple_ema.pct_change()


def _wma(s: pd.Series, n: int) -> pd.Series:
    weights = np.arange(1, n + 1)
    return s.rolling(n).apply(lambda x: np.dot(x, weights) / weights.sum(), raw=True)


def hull_ma(close: pd.Series, n: int = 20) -> pd.Series:
    half = max(int(n / 2), 1)
    sqrt_n = max(int(np.sqrt(n)), 1)
    raw_hull = 2 * _wma(close, half) - _wma(close, n)
    return _wma(raw_hull, sqrt_n)


def kama(close: pd.Series, n: int = 10, fast: int = 2, slow: int = 30) -> pd.Series:
    change = (close - close.shift(n)).abs()
    vol = close.diff().abs().rolling(n).sum()
    er = change / vol.replace(0, np.nan)
    fast_sc = 2 / (fast + 1)
    slow_sc = 2 / (slow + 1)
    sc = (er * (fast_sc - slow_sc) + slow_sc) ** 2

    result = close.copy()
    for i in range(n, len(close)):
        prev = result.iloc[i - 1]
        sc_i = sc.iloc[i] if not np.isnan(sc.iloc[i]) else slow_sc ** 2
        result.iloc[i] = prev + sc_i * (close.iloc[i] - prev)
    return result


def rolling_vwap(df: pd.DataFrame, n: int = 20) -> pd.Series:
    tp = (df["High"] + df["Low"] + df["Close"]) / 3
    pv = tp * df["Volume"]
    return pv.rolling(n).sum() / df["Volume"].rolling(n).sum()


def percent_b(close: pd.Series, n: int = 20, k: float = 2.0) -> pd.Series:
    _, upper, lower = bollinger(close, n, k)
    return (close - lower) / (upper - lower)


def keltner(df: pd.DataFrame, n: int = 20, mult: float = 2.0):
    mid = ema(df["Close"], n)
    rng = atr(df, n)
    return mid, mid + mult * rng, mid - mult * rng


def ultimate_oscillator(df: pd.DataFrame, s1: int = 7, s2: int = 14, s3: int = 28) -> pd.Series:
    prior_close = df["Close"].shift()
    lows = pd.concat([df["Low"], prior_close], axis=1).min(axis=1)
    highs = pd.concat([df["High"], prior_close], axis=1).max(axis=1)
    bp = df["Close"] - lows
    tr = highs - lows
    avg1 = bp.rolling(s1).sum() / tr.rolling(s1).sum()
    avg2 = bp.rolling(s2).sum() / tr.rolling(s2).sum()
    avg3 = bp.rolling(s3).sum() / tr.rolling(s3).sum()
    return 100 * (4 * avg1 + 2 * avg2 + avg3) / 7


def force_index(df: pd.DataFrame, n: int = 13) -> pd.Series:
    fi = df["Close"].diff() * df["Volume"]
    return fi.ewm(span=n, adjust=False).mean()


def chaikin_oscillator(df: pd.DataFrame, fast: int = 3, slow: int = 10) -> pd.Series:
    adl = ad_line(df)
    return ema(adl, fast) - ema(adl, slow)


def classic_pivot(df: pd.DataFrame):
    prev_h = df["High"].shift(1)
    prev_l = df["Low"].shift(1)
    prev_c = df["Close"].shift(1)
    pivot = (prev_h + prev_l + prev_c) / 3
    r1 = 2 * pivot - prev_l
    s1 = 2 * pivot - prev_h
    return pivot, r1, s1


def _streak(close: pd.Series) -> pd.Series:
    sign = np.sign(close.diff())
    streak = np.zeros(len(close))
    for i in range(1, len(close)):
        if pd.isna(sign.iloc[i]) or sign.iloc[i] == 0:
            streak[i] = 0
        elif sign.iloc[i] == sign.iloc[i - 1]:
            streak[i] = streak[i - 1] + sign.iloc[i]
        else:
            streak[i] = sign.iloc[i]
    return pd.Series(streak, index=close.index)


def percent_rank(s: pd.Series, n: int) -> pd.Series:
    def _rank(x):
        if len(x) < 2:
            return np.nan
        return (x < x[-1]).sum() / (len(x) - 1) * 100

    return s.rolling(n).apply(_rank, raw=True)


def connors_rsi(close: pd.Series, rsi_n: int = 3, streak_n: int = 2, rank_n: int = 100) -> pd.Series:
    r1 = rsi(close, rsi_n)
    r2 = rsi(_streak(close), streak_n)
    r3 = percent_rank(close.pct_change(1), rank_n)
    return (r1 + r2 + r3) / 3


# ---------------------------------------------------------------------------
# TREND strategies
# ---------------------------------------------------------------------------

def trend_ma_crossover(df, fast=10, slow=50):
    fast_ma, slow_ma = sma(df["Close"], fast), sma(df["Close"], slow)
    pos = pd.Series(np.where(fast_ma > slow_ma, 1, -1), index=df.index)
    return _clean_pos(pos)


def trend_ts_momentum(df, lookback=90):
    ret = df["Close"].pct_change(lookback)
    pos = pd.Series(np.where(ret > 0, 1, -1), index=df.index)
    pos[ret.isna()] = 0
    return _clean_pos(pos)


def trend_roc_momentum(df, n=12, threshold=0.02):
    roc = df["Close"].pct_change(n)
    pos = pd.Series(0, index=df.index)
    pos[roc > threshold] = 1
    pos[roc < -threshold] = -1
    return _clean_pos(pos)


def trend_macd(df, fast=12, slow=26, signal=9):
    macd_line = ema(df["Close"], fast) - ema(df["Close"], slow)
    signal_line = ema(macd_line, signal)
    pos = pd.Series(np.where(macd_line > signal_line, 1, -1), index=df.index)
    return _clean_pos(pos)


def trend_donchian_breakout(df, n=20):
    upper, lower = donchian(df, n)
    pos = pd.Series(np.nan, index=df.index)
    pos[df["Close"] >= upper] = 1
    pos[df["Close"] <= lower] = -1
    pos = pos.ffill().fillna(0)
    return _clean_pos(pos)


def trend_bollinger_breakout(df, n=20, k=2.0):
    _, upper, lower = bollinger(df["Close"], n, k)
    pos = pd.Series(np.nan, index=df.index)
    pos[df["Close"] > upper] = 1
    pos[df["Close"] < lower] = -1
    pos = pos.ffill().fillna(0)
    return _clean_pos(pos)


def trend_supertrend(df, n=10, mult=3.0):
    return _clean_pos(supertrend(df, n, mult))


def trend_psar(df, step=0.02, max_step=0.2):
    return _clean_pos(psar(df, step, max_step))


def trend_adx(df, n=14, threshold=25):
    plus_di, minus_di, adx_val = adx(df, n)
    pos = pd.Series(0, index=df.index)
    pos[(adx_val > threshold) & (plus_di > minus_di)] = 1
    pos[(adx_val > threshold) & (minus_di > plus_di)] = -1
    return _clean_pos(pos)


def trend_ichimoku(df, conv=9, base=26, span_b=52):
    conv_line, base_line, span_a, span_b_line = ichimoku(df, conv, base, span_b)
    cloud_top = pd.concat([span_a, span_b_line], axis=1).max(axis=1)
    cloud_bottom = pd.concat([span_a, span_b_line], axis=1).min(axis=1)
    pos = pd.Series(0, index=df.index)
    pos[(df["Close"] > cloud_top) & (conv_line > base_line)] = 1
    pos[(df["Close"] < cloud_bottom) & (conv_line < base_line)] = -1
    return _clean_pos(pos)


def trend_linreg_slope(df, n=20):
    slope = linreg_slope(df["Close"], n)
    pos = pd.Series(np.where(slope > 0, 1, -1), index=df.index)
    pos[slope.isna()] = 0
    return _clean_pos(pos)


def trend_aroon(df, n=25):
    up, down = aroon(df, n)
    pos = pd.Series(0, index=df.index)
    pos[up > down] = 1
    pos[down > up] = -1
    return _clean_pos(pos)


def trend_vortex(df, n=14):
    vi_plus, vi_minus = vortex(df, n)
    pos = pd.Series(np.where(vi_plus > vi_minus, 1, -1), index=df.index)
    return _clean_pos(pos)


def trend_trix(df, n=15, signal=9):
    trix_line = trix(df["Close"], n)
    signal_line = trix_line.rolling(signal).mean()
    pos = pd.Series(np.where(trix_line > signal_line, 1, -1), index=df.index)
    return _clean_pos(pos)


def trend_hull_ma(df, n=20):
    h = hull_ma(df["Close"], n)
    pos = pd.Series(np.where(df["Close"] > h, 1, -1), index=df.index)
    return _clean_pos(pos)


def trend_kama(df, n=10, fast=2, slow=30):
    k = kama(df["Close"], n, fast, slow)
    pos = pd.Series(np.where(df["Close"] > k, 1, -1), index=df.index)
    return _clean_pos(pos)


def trend_turtle(df, entry=20, exit=10):
    entry_upper = df["High"].rolling(entry).max().values
    entry_lower = df["Low"].rolling(entry).min().values
    exit_upper = df["High"].rolling(exit).max().values
    exit_lower = df["Low"].rolling(exit).min().values
    close = df["Close"].values

    pos = np.zeros(len(df))
    state = 0
    for i in range(len(df)):
        if np.isnan(entry_upper[i]) or np.isnan(exit_upper[i]):
            pos[i] = 0
            continue
        if state == 0:
            if close[i] >= entry_upper[i]:
                state = 1
            elif close[i] <= entry_lower[i]:
                state = -1
        elif state == 1 and close[i] <= exit_lower[i]:
            state = 0
        elif state == -1 and close[i] >= exit_upper[i]:
            state = 0
        pos[i] = state

    return _clean_pos(pd.Series(pos, index=df.index))


def trend_dual_momentum(df, lookback=126, trend_n=200):
    """Simplified single-asset dual momentum: absolute momentum + long-term trend filter."""
    momentum = df["Close"].pct_change(lookback)
    trend_ma_ = sma(df["Close"], trend_n)
    pos = pd.Series(0, index=df.index)
    pos[(momentum > 0) & (df["Close"] > trend_ma_)] = 1
    pos[(momentum < 0) & (df["Close"] < trend_ma_)] = -1
    return _clean_pos(pos)


def trend_elder_ray(df, n=13):
    ema_n = ema(df["Close"], n)
    bull_power = df["High"] - ema_n
    bear_power = df["Low"] - ema_n
    uptrend = ema_n.diff() > 0
    downtrend = ema_n.diff() < 0
    pos = pd.Series(0, index=df.index)
    pos[uptrend & (bear_power < 0) & (bear_power > bear_power.shift(1))] = 1
    pos[downtrend & (bull_power > 0) & (bull_power < bull_power.shift(1))] = -1
    return _clean_pos(pos)


# ---------------------------------------------------------------------------
# MEAN REVERSION strategies
# ---------------------------------------------------------------------------

def meanrev_rsi(df, n=14, lower=30, upper=70):
    r = rsi(df["Close"], n)
    pos = pd.Series(0, index=df.index)
    pos[r < lower] = 1
    pos[r > upper] = -1
    return _clean_pos(pos)


def meanrev_bollinger(df, n=20, k=2.0):
    _, upper, lower = bollinger(df["Close"], n, k)
    pos = pd.Series(0, index=df.index)
    pos[df["Close"] < lower] = 1
    pos[df["Close"] > upper] = -1
    return _clean_pos(pos)


def meanrev_zscore(df, n=20, threshold=2.0):
    mean = sma(df["Close"], n)
    sd = df["Close"].rolling(n).std()
    z = (df["Close"] - mean) / sd.replace(0, np.nan)
    pos = pd.Series(0, index=df.index)
    pos[z < -threshold] = 1
    pos[z > threshold] = -1
    return _clean_pos(pos)


def meanrev_stochastic(df, k=14, d=3, lower=20, upper=80):
    _, pct_d = stochastic(df, k, d)
    pos = pd.Series(0, index=df.index)
    pos[pct_d < lower] = 1
    pos[pct_d > upper] = -1
    return _clean_pos(pos)


def meanrev_cci(df, n=20, threshold=100):
    c = cci(df, n)
    pos = pd.Series(0, index=df.index)
    pos[c < -threshold] = 1
    pos[c > threshold] = -1
    return _clean_pos(pos)


def meanrev_williams_r(df, n=14, lower=-80, upper=-20):
    wr = williams_r(df, n)
    pos = pd.Series(0, index=df.index)
    pos[wr < lower] = 1
    pos[wr > upper] = -1
    return _clean_pos(pos)


def meanrev_keltner(df, n=20, mult=2.0):
    _, upper, lower = keltner(df, n, mult)
    pos = pd.Series(0, index=df.index)
    pos[df["Close"] < lower] = 1
    pos[df["Close"] > upper] = -1
    return _clean_pos(pos)


def meanrev_vwap(df, n=20, threshold=0.02):
    vwap_ = rolling_vwap(df, n)
    dev = (df["Close"] - vwap_) / vwap_
    pos = pd.Series(0, index=df.index)
    pos[dev < -threshold] = 1
    pos[dev > threshold] = -1
    return _clean_pos(pos)


def meanrev_percent_b(df, n=20, k=2.0, lower=0.05, upper=0.95):
    pb = percent_b(df["Close"], n, k)
    pos = pd.Series(0, index=df.index)
    pos[pb < lower] = 1
    pos[pb > upper] = -1
    return _clean_pos(pos)


def meanrev_connors_rsi(df, rsi_n=3, streak_n=2, rank_n=100, lower=10, upper=90):
    crsi = connors_rsi(df["Close"], rsi_n, streak_n, rank_n)
    pos = pd.Series(0, index=df.index)
    pos[crsi < lower] = 1
    pos[crsi > upper] = -1
    return _clean_pos(pos)


def meanrev_ultimate_osc(df, s1=7, s2=14, s3=28, lower=30, upper=70):
    uo = ultimate_oscillator(df, s1, s2, s3)
    pos = pd.Series(0, index=df.index)
    pos[uo < lower] = 1
    pos[uo > upper] = -1
    return _clean_pos(pos)


def meanrev_gap_fade(df, min_gap=0.02):
    gap = (df["Open"] - df["Close"].shift(1)) / df["Close"].shift(1)
    pos = pd.Series(0, index=df.index)
    pos[gap > min_gap] = -1
    pos[gap < -min_gap] = 1
    return _clean_pos(pos)


# ---------------------------------------------------------------------------
# VOLUME strategies
# ---------------------------------------------------------------------------

def volume_obv_trend(df, n=20):
    o = obv(df)
    o_ma = sma(o, n)
    pos = pd.Series(np.where(o > o_ma, 1, -1), index=df.index)
    return _clean_pos(pos)


def volume_cmf(df, n=20, threshold=0.0):
    c = cmf(df, n)
    pos = pd.Series(0, index=df.index)
    pos[c > threshold] = 1
    pos[c < -threshold] = -1
    return _clean_pos(pos)


def volume_mfi(df, n=14, lower=20, upper=80):
    m = mfi(df, n)
    pos = pd.Series(0, index=df.index)
    pos[m < lower] = 1
    pos[m > upper] = -1
    return _clean_pos(pos)


def volume_surge(df, n=20, mult=2.0):
    vol_ma = sma(df["Volume"], n)
    surge = df["Volume"] > mult * vol_ma
    ret = df["Close"].pct_change()
    pos = pd.Series(0, index=df.index)
    pos[surge & (ret > 0)] = 1
    pos[surge & (ret < 0)] = -1
    return _clean_pos(pos)


def volume_force_index(df, n=13):
    fi = force_index(df, n)
    pos = pd.Series(np.where(fi > 0, 1, -1), index=df.index)
    return _clean_pos(pos)


def volume_chaikin_osc(df, fast=3, slow=10):
    co = chaikin_oscillator(df, fast, slow)
    pos = pd.Series(np.where(co > 0, 1, -1), index=df.index)
    return _clean_pos(pos)


# ---------------------------------------------------------------------------
# VOLATILITY strategies
# ---------------------------------------------------------------------------

def volatility_atr_breakout(df, n=14, mult=1.5):
    atr_n = atr(df, n)
    upper = df["Close"].shift(1) + mult * atr_n
    lower = df["Close"].shift(1) - mult * atr_n
    pos = pd.Series(np.nan, index=df.index)
    pos[df["Close"] > upper] = 1
    pos[df["Close"] < lower] = -1
    pos = pos.ffill().fillna(0)
    return _clean_pos(pos)


def volatility_breakout(df, n=20, mult=1.5):
    sd = df["Close"].pct_change().rolling(n).std()
    ret = df["Close"].pct_change()
    pos = pd.Series(0, index=df.index)
    pos[ret > mult * sd] = 1
    pos[ret < -mult * sd] = -1
    return _clean_pos(pos)


def volatility_squeeze_breakout(df, bb_n=20, bb_k=2.0, kc_n=20, kc_mult=1.5):
    mid_bb, upper_bb, lower_bb = bollinger(df["Close"], bb_n, bb_k)
    _, upper_kc, lower_kc = keltner(df, kc_n, kc_mult)
    squeeze = (upper_bb < upper_kc) & (lower_bb > lower_kc)
    released = (~squeeze) & squeeze.shift(1).fillna(False)
    mom = df["Close"] - mid_bb

    raw = pd.Series(np.nan, index=df.index)
    raw[released & (mom > 0)] = 1
    raw[released & (mom < 0)] = -1
    raw[squeeze] = 0
    pos = raw.ffill().fillna(0)
    return _clean_pos(pos)


# ---------------------------------------------------------------------------
# PATTERN strategies
# ---------------------------------------------------------------------------

def pattern_engulfing(df):
    o, c = df["Open"], df["Close"]
    bullish = (c > o) & (c.shift(1) < o.shift(1)) & (c >= o.shift(1)) & (o <= c.shift(1))
    bearish = (c < o) & (c.shift(1) > o.shift(1)) & (o >= c.shift(1)) & (c <= o.shift(1))
    pos = pd.Series(0, index=df.index)
    pos[bullish] = 1
    pos[bearish] = -1
    return _clean_pos(pos)


def pattern_three_bar_reversal(df):
    c = df["Close"]
    down_streak = (c.shift(1) < c.shift(2)) & (c.shift(2) < c.shift(3))
    up_streak = (c.shift(1) > c.shift(2)) & (c.shift(2) > c.shift(3))
    pos = pd.Series(0, index=df.index)
    pos[down_streak & (c > c.shift(1))] = 1
    pos[up_streak & (c < c.shift(1))] = -1
    return _clean_pos(pos)


def pattern_higher_highs_lows(df, n=5):
    prior_high = df["High"].rolling(n).max().shift(1)
    prior_low = df["Low"].rolling(n).min().shift(1)
    hh = df["High"] > prior_high
    hl = df["Low"] > prior_low
    ll = df["Low"] < prior_low
    lh = df["High"] < prior_high
    pos = pd.Series(0, index=df.index)
    pos[hh & hl] = 1
    pos[ll & lh] = -1
    return _clean_pos(pos)


def pattern_pivot_bounce(df):
    _, r1, s1 = classic_pivot(df)
    pos = pd.Series(0, index=df.index)
    pos[(df["Low"] <= s1) & (df["Close"] > s1)] = 1
    pos[(df["High"] >= r1) & (df["Close"] < r1)] = -1
    return _clean_pos(pos)


# ---------------------------------------------------------------------------
# COMPOSITE strategies
# ---------------------------------------------------------------------------

def composite_macd_rsi(df, fast=12, slow=26, signal=9, rsi_n=14, rsi_lower=40, rsi_upper=60):
    macd_line = ema(df["Close"], fast) - ema(df["Close"], slow)
    signal_line = ema(macd_line, signal)
    r = rsi(df["Close"], rsi_n)
    pos = pd.Series(0, index=df.index)
    pos[(macd_line > signal_line) & (r > rsi_upper)] = 1
    pos[(macd_line < signal_line) & (r < rsi_lower)] = -1
    return _clean_pos(pos)


def composite_triple_screen(df, tide_n=50, wave_n=14, rsi_lower=30, rsi_upper=70):
    tide = sma(df["Close"], tide_n)
    tide_up = tide.diff() > 0
    tide_down = tide.diff() < 0
    r = rsi(df["Close"], wave_n)
    pos = pd.Series(0, index=df.index)
    pos[tide_up & (r < rsi_lower)] = 1
    pos[tide_down & (r > rsi_upper)] = -1
    return _clean_pos(pos)


def composite_chandelier(df, n=22, mult=3.0):
    atr_n = atr(df, n)
    highest = df["High"].rolling(n).max()
    lowest = df["Low"].rolling(n).min()
    long_stop = highest - mult * atr_n
    short_stop = lowest + mult * atr_n
    raw = pd.Series(np.nan, index=df.index)
    raw[df["Close"] > long_stop] = 1
    raw[df["Close"] < short_stop] = -1
    pos = raw.ffill().fillna(0)
    return _clean_pos(pos)


# ---------------------------------------------------------------------------
# Config grid
# ---------------------------------------------------------------------------

def build_configs() -> list[tuple[str, callable, dict, str]]:
    """Return (name, function, params, category) tuples spanning the full grid."""
    configs: list[tuple[str, callable, dict, str]] = []

    def add(name, func, params, category):
        configs.append((name, func, params, category))

    # ---- TREND ----
    for fast, slow in [(5, 20), (10, 30), (10, 50), (20, 50), (20, 100), (50, 200)]:
        add(f"ma_crossover_{fast}_{slow}", trend_ma_crossover, {"fast": fast, "slow": slow}, "trend")

    for lb in [21, 63, 90, 126, 189, 252]:
        add(f"ts_momentum_{lb}", trend_ts_momentum, {"lookback": lb}, "trend")

    for n, th in itertools.product([10, 20, 50], [0.0, 0.02, 0.05]):
        add(f"roc_momentum_{n}_{th}", trend_roc_momentum, {"n": n, "threshold": th}, "trend")

    for fast, slow, sig in [(12, 26, 9), (5, 35, 5), (8, 17, 9), (19, 39, 9)]:
        add(f"macd_{fast}_{slow}_{sig}", trend_macd, {"fast": fast, "slow": slow, "signal": sig}, "trend")

    for n in [10, 20, 55, 100]:
        add(f"donchian_breakout_{n}", trend_donchian_breakout, {"n": n}, "trend")

    for n, k in itertools.product([10, 20, 30], [1.5, 2.0, 2.5]):
        add(f"bollinger_breakout_{n}_{k}", trend_bollinger_breakout, {"n": n, "k": k}, "trend")

    for n, mult in itertools.product([7, 10, 14], [2.0, 3.0, 4.0]):
        add(f"supertrend_{n}_{mult}", trend_supertrend, {"n": n, "mult": mult}, "trend")

    for step, max_step in [(0.02, 0.2), (0.01, 0.1), (0.03, 0.3)]:
        add(f"psar_{step}_{max_step}", trend_psar, {"step": step, "max_step": max_step}, "trend")

    for n, th in itertools.product([14, 21], [20, 25, 30]):
        add(f"adx_trend_{n}_{th}", trend_adx, {"n": n, "threshold": th}, "trend")

    for conv, base, spanb in [(9, 26, 52), (7, 22, 44), (10, 30, 60)]:
        add(f"ichimoku_{conv}_{base}_{spanb}", trend_ichimoku, {"conv": conv, "base": base, "span_b": spanb}, "trend")

    for n in [10, 20, 50, 100]:
        add(f"linreg_slope_{n}", trend_linreg_slope, {"n": n}, "trend")

    for n in [14, 25, 50]:
        add(f"aroon_{n}", trend_aroon, {"n": n}, "trend")

    for n in [10, 14, 21]:
        add(f"vortex_{n}", trend_vortex, {"n": n}, "trend")

    for n in [9, 15, 21]:
        add(f"trix_{n}_9", trend_trix, {"n": n, "signal": 9}, "trend")

    for n in [9, 20, 50]:
        add(f"hull_ma_{n}", trend_hull_ma, {"n": n}, "trend")

    for n, fast, slow in [(10, 2, 30), (20, 2, 30), (10, 2, 20)]:
        add(f"kama_{n}_{fast}_{slow}", trend_kama, {"n": n, "fast": fast, "slow": slow}, "trend")

    for entry, exit_ in [(20, 10), (55, 20), (40, 15)]:
        add(f"turtle_{entry}_{exit_}", trend_turtle, {"entry": entry, "exit": exit_}, "trend")

    for lb, tn in itertools.product([63, 126, 252], [100, 150, 200]):
        add(f"dual_momentum_{lb}_{tn}", trend_dual_momentum, {"lookback": lb, "trend_n": tn}, "trend")

    for n in [10, 13, 20]:
        add(f"elder_ray_{n}", trend_elder_ray, {"n": n}, "trend")

    # ---- MEAN REVERSION ----
    for n, lower, upper in itertools.product([7, 14, 21], [20, 30], [70, 80]):
        add(f"rsi_revert_{n}_{lower}_{upper}", meanrev_rsi, {"n": n, "lower": lower, "upper": upper}, "meanrev")

    for n, k in itertools.product([10, 20, 30], [1.5, 2.0, 2.5]):
        add(f"bollinger_revert_{n}_{k}", meanrev_bollinger, {"n": n, "k": k}, "meanrev")

    for n, th in itertools.product([10, 20, 50], [1.5, 2.0, 2.5]):
        add(f"zscore_revert_{n}_{th}", meanrev_zscore, {"n": n, "threshold": th}, "meanrev")

    for k, d in itertools.product([14, 21], [3, 5]):
        add(f"stochastic_{k}_{d}", meanrev_stochastic, {"k": k, "d": d, "lower": 20, "upper": 80}, "meanrev")

    for n, th in itertools.product([14, 20, 30], [100, 150, 200]):
        add(f"cci_revert_{n}_{th}", meanrev_cci, {"n": n, "threshold": th}, "meanrev")

    for n, lower, upper in itertools.product([14, 21], [-90, -80], [-20, -10]):
        add(f"williams_r_{n}_{lower}_{upper}", meanrev_williams_r, {"n": n, "lower": lower, "upper": upper}, "meanrev")

    for n, mult in itertools.product([10, 20, 30], [1.5, 2.0, 2.5]):
        add(f"keltner_revert_{n}_{mult}", meanrev_keltner, {"n": n, "mult": mult}, "meanrev")

    for n, th in itertools.product([10, 20, 30], [0.01, 0.02, 0.03]):
        add(f"vwap_revert_{n}_{th}", meanrev_vwap, {"n": n, "threshold": th}, "meanrev")

    for lower, upper in itertools.product([0.0, 0.05], [0.95, 1.0]):
        add(f"percent_b_{lower}_{upper}", meanrev_percent_b, {"n": 20, "k": 2.0, "lower": lower, "upper": upper}, "meanrev")

    for rsi_n, streak_n, rank_n in [(3, 2, 100), (2, 3, 50), (3, 3, 100)]:
        add(
            f"connors_rsi_{rsi_n}_{streak_n}_{rank_n}",
            meanrev_connors_rsi,
            {"rsi_n": rsi_n, "streak_n": streak_n, "rank_n": rank_n, "lower": 10, "upper": 90},
            "meanrev",
        )

    for lower, upper in [(30, 70), (20, 80), (35, 65)]:
        add(f"ultimate_osc_{lower}_{upper}", meanrev_ultimate_osc, {"s1": 7, "s2": 14, "s3": 28, "lower": lower, "upper": upper}, "meanrev")

    for min_gap in [0.01, 0.02, 0.03, 0.05]:
        add(f"gap_fade_{min_gap}", meanrev_gap_fade, {"min_gap": min_gap}, "meanrev")

    # ---- VOLUME ----
    for n in [10, 20, 50]:
        add(f"obv_trend_{n}", volume_obv_trend, {"n": n}, "volume")

    for n, th in itertools.product([10, 20, 30], [0.0, 0.05, -0.05]):
        add(f"cmf_{n}_{th}", volume_cmf, {"n": n, "threshold": th}, "volume")

    for n in [14, 21]:
        add(f"mfi_{n}", volume_mfi, {"n": n, "lower": 20, "upper": 80}, "volume")

    for n, mult in itertools.product([10, 20, 30], [1.5, 2.0, 3.0]):
        add(f"volume_surge_{n}_{mult}", volume_surge, {"n": n, "mult": mult}, "volume")

    for n in [10, 13, 20]:
        add(f"force_index_{n}", volume_force_index, {"n": n}, "volume")

    for fast, slow in [(3, 10), (5, 15), (3, 20)]:
        add(f"chaikin_osc_{fast}_{slow}", volume_chaikin_osc, {"fast": fast, "slow": slow}, "volume")

    # ---- VOLATILITY ----
    for n, mult in itertools.product([10, 14, 21], [1.0, 1.5, 2.0]):
        add(f"atr_breakout_{n}_{mult}", volatility_atr_breakout, {"n": n, "mult": mult}, "volatility")

    for n, mult in itertools.product([10, 20, 30], [1.0, 1.5, 2.0]):
        add(f"vol_breakout_{n}_{mult}", volatility_breakout, {"n": n, "mult": mult}, "volatility")

    for kc_mult in [1.0, 1.5, 2.0]:
        add(
            f"squeeze_breakout_20_{kc_mult}",
            volatility_squeeze_breakout,
            {"bb_n": 20, "bb_k": 2.0, "kc_n": 20, "kc_mult": kc_mult},
            "volatility",
        )

    # ---- PATTERN ----
    add("engulfing", pattern_engulfing, {}, "pattern")
    add("three_bar_reversal", pattern_three_bar_reversal, {}, "pattern")
    for n in [3, 5, 10, 20]:
        add(f"higher_highs_lows_{n}", pattern_higher_highs_lows, {"n": n}, "pattern")
    add("pivot_bounce", pattern_pivot_bounce, {}, "pattern")

    # ---- COMPOSITE ----
    for rl, ru in itertools.product([40, 45], [55, 60]):
        add(
            f"macd_rsi_{rl}_{ru}",
            composite_macd_rsi,
            {"fast": 12, "slow": 26, "signal": 9, "rsi_n": 14, "rsi_lower": rl, "rsi_upper": ru},
            "composite",
        )

    for tide_n, wave_n in itertools.product([50, 100], [14, 21]):
        add(
            f"triple_screen_{tide_n}_{wave_n}",
            composite_triple_screen,
            {"tide_n": tide_n, "wave_n": wave_n, "rsi_lower": 30, "rsi_upper": 70},
            "composite",
        )

    for n, mult in itertools.product([14, 22], [2.0, 3.0]):
        add(f"chandelier_{n}_{mult}", composite_chandelier, {"n": n, "mult": mult}, "composite")

    return configs


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("=" * 70)
    print("LAYER 1: DATA + STRATEGY LIBRARY")
    print("=" * 70)

    print(f"\nDownloading {len(ASSETS)} assets from {START_DATE} to {END_DATE}...")
    data = download_data()
    print(f"\nLoaded {len(data)}/{len(ASSETS)} assets (min {MIN_BARS} bars each).")

    configs = build_configs()
    by_cat: dict[str, int] = {}
    for _, _, _, cat in configs:
        by_cat[cat] = by_cat.get(cat, 0) + 1

    print(f"\nBuilt {len(configs)} strategy configs across {len(by_cat)} categories:")
    for cat, n in sorted(by_cat.items()):
        print(f"  {cat:12s}: {n}")

    total_pairs = len(configs) * len(data)
    print(f"\n{len(configs)} configs x {len(data)} assets = {total_pairs} (config, asset) backtest pairs.")

    if data:
        ref_ticker = "SPY" if "SPY" in data else next(iter(data))
        ref_df = data[ref_ticker]
        print(f"\nSmoke-testing all {len(configs)} configs on {ref_ticker}...")
        failures = []
        for name, func, params, cat in configs:
            try:
                pos = func(ref_df, **params)
                vals = set(pd.unique(pos.dropna()))
                assert vals.issubset({-1, 0, 1}), f"unexpected values {vals}"
                assert len(pos) == len(ref_df), "length mismatch"
            except Exception as exc:  # noqa: BLE001
                failures.append((name, str(exc)))

        if failures:
            print(f"  {len(failures)} config(s) failed:")
            for name, err in failures[:20]:
                print(f"    {name}: {err}")
        else:
            print("  All configs ran cleanly and returned valid {-1, 0, 1} position series.")
    else:
        print("\nNo data downloaded; skipping smoke test.")

    print("\nLayer 1 complete. `ASSETS`, `download_data()`, and `build_configs()` are importable for Layer 2.")
