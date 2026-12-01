import math
import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
import requests


SUPPORTED_SYMBOLS = ("BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT")
INTERVAL_TO_MEXC = {
    "5m": ("5m", 300),
    "15m": ("15m", 900),
    "1h": ("60m", 3600),
    "1d": ("1d", 86400),
}


class MarketDataError(RuntimeError):
    """Error controlado en la descarga o validación de datos de MEXC."""


def fetch_closed_mexc_candles(
    symbol: str,
    interval: str,
    limit: int = 80,
    max_retries: int = 3,
    max_data_age_seconds: int = 172800,
    base_url: str = "https://api.mexc.com",
    now_ms: Optional[int] = None,
) -> pd.DataFrame:
    """
    Consulta velas públicas OHLCV en MEXC sin usar API keys privadas.
    Descarta cualquier vela aún abierta, verifica orden cronológico, validez numérica
    y rechaza datos atrasados si superan max_data_age_seconds.
    """
    if symbol not in SUPPORTED_SYMBOLS:
        raise MarketDataError(f"Símbolo no permitido: {symbol}. Permitidos: {SUPPORTED_SYMBOLS}")
    if interval not in INTERVAL_TO_MEXC:
        raise MarketDataError(f"Intervalo no permitido: {interval}. Permitidos: {list(INTERVAL_TO_MEXC.keys())}")

    mexc_interval, step_sec = INTERVAL_TO_MEXC[interval]
    url = f"{base_url}/api/v3/klines"
    params = {"symbol": symbol, "interval": mexc_interval, "limit": limit}

    last_exc: Optional[Exception] = None
    raw: Any = None
    for attempt in range(max_retries):
        try:
            resp = requests.get(url, params=params, timeout=10)
            if resp.status_code == 429:
                raise MarketDataError("MEXC API devolvió límite de solicitudes (HTTP 429).")
            resp.raise_for_status()
            raw = resp.json()
            break
        except Exception as exc:
            last_exc = exc
            if attempt < max_retries - 1:
                time.sleep(0.4 * (2 ** attempt))
    if raw is None:
        raise MarketDataError(f"MEXC API sin respuesta tras {max_retries} reintentos: {last_exc}")

    if not isinstance(raw, list) or len(raw) < 35:
        raise MarketDataError(f"MEXC devolvió datos insuficientes ({len(raw) if isinstance(raw, list) else 0} velas).")

    rows = []
    ref_now_ms = int(now_ms if now_ms is not None else time.time() * 1000)

    for k in raw:
        open_ms = int(k[0])
        open_p = float(k[1])
        high_p = float(k[2])
        low_p = float(k[3])
        close_p = float(k[4])
        vol = float(k[5])
        close_ms = int(k[6]) if len(k) > 6 and k[6] is not None else (open_ms + step_sec * 1000 - 1)

        # Excluir velas todavía abiertas
        if close_ms > ref_now_ms:
            continue

        if not all(math.isfinite(x) for x in (open_p, high_p, low_p, close_p, vol)):
            continue
        if min(open_p, high_p, low_p, close_p) <= 0 or vol < 0 or low_p > high_p:
            continue

        rows.append({
            "open_time_ms": open_ms,
            "close_time_ms": close_ms,
            "close_time_utc": datetime.fromtimestamp(close_ms / 1000.0, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "open": open_p,
            "high": high_p,
            "low": low_p,
            "close": close_p,
            "volume": vol,
        })

    if len(rows) < 25:
        raise MarketDataError("No hay suficientes velas cerradas válidas tras filtrar velas abiertas/inválidas.")

    df = pd.DataFrame(rows).sort_values("close_time_ms").drop_duplicates("close_time_ms", keep="last").reset_index(drop=True)

    # Control de antigüedad máxima del dato
    latest_close_ms = int(df["close_time_ms"].iloc[-1])
    age_seconds = (ref_now_ms - latest_close_ms) / 1000.0
    effective_max_age = max(max_data_age_seconds, step_sec * 2)
    if age_seconds > effective_max_age:
        raise MarketDataError(
            f"Dato atrasado para {symbol} ({interval}): última vela cerrada tiene {age_seconds:.0f}s de antigüedad (límite {effective_max_age}s)."
        )

    return compute_indicators(df)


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
