import math
from datetime import datetime, timezone
from typing import Optional
import numpy as np
import pandas as pd
import yfinance as yf

from .config import HISTORY_START_DATE, SELECTED_TICKERS


SUPPORTED_SYMBOLS = SELECTED_TICKERS


class MarketDataError(RuntimeError):
    """Error controlado en la descarga o validación de datos de mercado."""


def compute_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Calcula indicadores técnicos exclusivamente con historia cerrada hasta cada barra t."""
    out = df.copy()
    out["ret"] = out["close"].pct_change()
    out["ema10"] = out["close"].ewm(span=10, adjust=False).mean()
    out["ema20"] = out["close"].ewm(span=20, adjust=False).mean()
    out["sma20"] = out["close"].rolling(20).mean()
    out["vol20"] = out["ret"].rolling(20).std(ddof=1)

    delta_c = out["close"].diff()
    gain = delta_c.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    loss = (-delta_c.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    out["rsi14"] = (100.0 - (100.0 / (1.0 + rs))).fillna(50.0)

    ema12 = out["close"].ewm(span=12, adjust=False).mean()
    ema26 = out["close"].ewm(span=26, adjust=False).mean()
    macd_line = ema12 - ema26
    macd_sig = macd_line.ewm(span=9, adjust=False).mean()
    out["macd_line"] = macd_line
    out["macd_signal"] = macd_sig
    out["macd_hist"] = macd_line - macd_sig

    for k in range(20):
        out[f"lag_{k}"] = out["ret"].shift(k)

    return out.reset_index(drop=True)


def fetch_historical_candles(
    symbol: str,
    start_date: str = HISTORY_START_DATE,
    end_date: Optional[str] = None,
    exclude_today: bool = True,
) -> pd.DataFrame:
    """
    Descarga velas diarias desde start_date (por defecto 2020-01-01) para tus 6 activos:
    NVDA, TSLA, COST, SPY, GLD, BTC-USD.
    """
    if symbol not in SUPPORTED_SYMBOLS:
        raise MarketDataError(f"Símbolo no permitido: {symbol}. Permitidos: {SUPPORTED_SYMBOLS}")

    try:
        df_raw = yf.download(
            tickers=symbol,
            start=start_date,
            end=end_date,
            interval="1d",
            auto_adjust=True,
            progress=False,
        )
    except Exception as exc:
        raise MarketDataError(f"Error consultando datos históricos para {symbol}: {exc}") from exc

    if df_raw is None or df_raw.empty:
        raise MarketDataError(f"No se obtuvieron datos históricos para {symbol} desde {start_date}.")

    if isinstance(df_raw.columns, pd.MultiIndex):
        df_raw.columns = df_raw.columns.get_level_values(0)

    today_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    rows = []

    for idx, row in df_raw.iterrows():
        dt = pd.Timestamp(idx)
        day_str = dt.strftime("%Y-%m-%d")
        if exclude_today and day_str >= today_str:
            continue

        close_dt = dt.tz_localize(timezone.utc) if dt.tzinfo is None else dt.tz_convert(timezone.utc)
        open_p = float(row["Open"])
        high_p = float(row["High"])
        low_p = float(row["Low"])
        close_p = float(row["Close"])
        vol = float(row["Volume"]) if "Volume" in row and pd.notna(row["Volume"]) else 0.0

        if not all(math.isfinite(x) for x in (open_p, high_p, low_p, close_p, vol)):
            continue
        if min(open_p, high_p, low_p, close_p) <= 0 or vol < 0 or low_p > high_p:
            continue

        ts_ms = int(close_dt.timestamp() * 1000)
        rows.append({
            "open_time_ms": ts_ms,
            "close_time_ms": ts_ms,
            "close_time_utc": close_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "open": open_p,
            "high": high_p,
            "low": low_p,
            "close": close_p,
            "volume": vol,
        })

    if len(rows) < 30:
        raise MarketDataError(f"Insuficientes velas cerradas válidas para {symbol} ({len(rows)}).")

    df_clean = (
        pd.DataFrame(rows)
        .sort_values("close_time_ms")
        .drop_duplicates("close_time_ms", keep="last")
        .reset_index(drop=True)
    )
    return compute_indicators(df_clean)