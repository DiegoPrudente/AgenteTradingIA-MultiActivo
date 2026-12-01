import asyncio
import json
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd
import requests
from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from .benchmark_te import run_te_benchmark
from .config import MODELS_DIR, settings
from .database import TradingDatabase
from .mexc_client import MarketDataError, SUPPORTED_SYMBOLS, fetch_closed_mexc_candles
from .ml_service import MLModelService
from .risk_and_paper import determine_rule_signal, execute_trading_cycle


db = TradingDatabase(
    db_path=settings.DB_PATH,
    initial_capital=settings.RISK.initial_capital_usdt,
    default_symbol=settings.DEFAULT_SYMBOL,
    default_interval=settings.DEFAULT_INTERVAL,
)
ml_service = MLModelService(MODELS_DIR)
_te_benchmark_cache: Optional[Dict[str, Any]] = None
_cycle_task: Optional[asyncio.Task] = None


def require_gateway_api_key(x_api_key: Optional[str] = Header(default=None)):
    """
    Protege el acceso al backend/gateway del LLM y a los controles de ejecución.
    Rechaza peticiones sin clave o con clave incorrecta (Sección 14 y 15).
    """
    expected = settings.AGENT_API_KEY
    if not expected:
        db.log_error("gateway_auth", "CRITICAL", "AGENT_API_KEY no configurada en el servidor (.env).", True)
        raise HTTPException(status_code=500, detail="AGENT_API_KEY no configurada en el servidor.")
    if not x_api_key or x_api_key != expected:
        db.log_error("invalid_api_key", "WARNING", "Intento de acceso con API Key ausente o incorrecta rechazado (401).", True)
        raise HTTPException(status_code=401, detail="API Key privada ausente o incorrecta.")
    return True


def _run_live_cycle_sync(symbol: Optional[str] = None, interval: Optional[str] = None, ignore_status_check: bool = False) -> Dict[str, Any]:
    state = db.get_state()
    sym = symbol or state["symbol"]
    itv = interval or state["interval"]
    if sym != state["symbol"] or itv != state["interval"]:
        db.update_state(symbol=sym, interval=itv)

    try:
        df_closed = fetch_closed_mexc_candles(
            symbol=sym,
            interval=itv,
            limit=80,
            max_data_age_seconds=settings.RISK.max_data_age_seconds,
            base_url=settings.MEXC_BASE_URL,
        )
        y_hat = ml_service.predict_latest_row(df_closed)
    except (MarketDataError, ValueError) as exc:
        db.log_error("market_or_ml_error", "ERROR", str(exc), True)
        db.update_state(status="PAUSED")
        raise HTTPException(status_code=503, detail=f"Ciclo pausado por falla en datos/ML: {exc}")

    latest_row = df_closed.iloc[-1]
    return execute_trading_cycle(
        db=db,
        risk=settings.RISK,
        candle_row=latest_row,
        y_hat=y_hat,
        model_version=ml_service.model_version,
        mode="LIVE",
        symbol=sym,
        interval=itv,
        ollama_url=settings.OLLAMA_URL,
        ollama_model=settings.OLLAMA_MODEL,
        allow_real_trading=settings.ALLOW_REAL_TRADING,
        ignore_status_check=ignore_status_check,
        use_llm=True,
    )


async def _scheduler_loop():
    while True:
        await asyncio.sleep(settings.CYCLE_SECONDS)
        st = db.get_state()
        if st["status"] != "RUNNING":
            continue
        try:
            _run_live_cycle_sync(st["symbol"], st["interval"], ignore_status_check=False)
        except Exception:
            pass


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _cycle_task
    assert settings.ALLOW_REAL_TRADING is False, "El modo real debe permanecer estrictamente deshabilitado."
    _cycle_task = asyncio.create_task(_scheduler_loop())
    try:
        yield
    finally:
        if _cycle_task:
            _cycle_task.cancel()


app = FastAPI(
    title="Agente de Trading IA — Paper Trading & Ollama Local",
    version=settings.VERSION,
    description="Backend autenticado con modelo LSTM congelado, Ollama local JSON, controles de riesgo deterministas y simulador Paper en SQLite.",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class CycleRequest(BaseModel):
    symbol: str = Field(default="BTCUSDT")
    interval: str = Field(default="1d")


class ReplayRequest(BaseModel):
    cycles: int = Field(default=25, ge=20, le=298)
    use_llm: bool = Field(default=False)
    start_offset: int = Field(default=248, ge=0, le=273)


class ResetRequest(BaseModel):
    symbol: str = Field(default="BTCUSDT")
    interval: str = Field(default="1d")


@app.get("/api/health")
def health():
    ollama_ok = False
    try:
        r = requests.get("http://localhost:11434/api/tags", timeout=1.5)
        ollama_ok = r.status_code == 200
    except Exception:
        ollama_ok = False

    return {
        "status": "ok",
        "version": settings.VERSION,
        "simulation_only": not settings.ALLOW_REAL_TRADING,
        "real_trading_blocked": True,
        "model_version": ml_service.model_version,
        "ollama_model": settings.OLLAMA_MODEL,
        "ollama_connected": ollama_ok,
        "supported_symbols": list(SUPPORTED_SYMBOLS),
    }


@app.get("/api/dashboard")
def get_dashboard(mode: Optional[str] = None):
    state = db.get_state()
    decisions = db.get_decisions(limit=40, mode=mode)
    orders = db.get_orders(limit=40, mode=mode)
    errors = db.get_errors(limit=20)
    curve = db.get_equity_curve(mode=mode, limit=300)

    latest_price = decisions[0]["close_price"] if decisions else None
    equity = float(state["cash_usdt"])
    if latest_price and float(state["btc_qty"]) > 0:
        equity += float(state["btc_qty"]) * float(latest_price)
    elif state["entry_price"] and float(state["btc_qty"]) > 0:
        equity += float(state["btc_qty"]) * float(state["entry_price"])

    init_cap = float(state["initial_capital"])
    net_ret_pct = ((equity / init_cap) - 1.0) * 100.0 if init_cap > 0 else 0.0

    closed_orders = [o for o in orders if o["side"] == "SELL" and o["realized_pnl_usdt"] is not None]
    wins = sum(1 for o in closed_orders if float(o["realized_pnl_usdt"]) > 0)
    win_rate_pct = (wins / len(closed_orders) * 100.0) if closed_orders else None

    if curve:
        eqs = np.array([init_cap] + [float(p["equity_after"]) for p in curve], dtype=float)
        peaks = np.maximum.accumulate(eqs)
        max_dd_pct = float(np.min((eqs - peaks) / peaks)) * 100.0
    else:
        max_dd_pct = 0.0

    # Estado en vivo sugerido actual (solo lectura pública para panel visual)
    live_preview = None
    try:
        df_live = fetch_closed_mexc_candles(
            symbol=state["symbol"],
            interval=state["interval"],
            limit=80,
            max_data_age_seconds=settings.RISK.max_data_age_seconds,
            base_url=settings.MEXC_BASE_URL,
        )
        y_hat_live = ml_service.predict_latest_row(df_live)
        last = df_live.iloc[-1]
        sig, reason, tp, sl = determine_rule_signal(
            row=last,
            y_hat=y_hat_live,
            in_position=float(state["btc_qty"]) > 1e-10,
            entry_price=state["entry_price"],
            stop_loss=state["stop_loss"],
            take_profit=state["take_profit"],
            risk=settings.RISK,
        )
        live_preview = {
            "symbol": state["symbol"],
            "interval": state["interval"],
            "candle_close_time": str(last["close_time_utc"]),
            "close": round(float(last["close"]), 2),
            "y_hat": round(float(y_hat_live), 6),
            "ema10": round(float(last["ema10"]), 2),
            "ema20": round(float(last["ema20"]), 2),
            "rsi14": round(float(last["rsi14"]), 2),
            "macd_hist": round(float(last["macd_hist"]), 4),
            "rule_signal": sig,
            "rule_reason": reason,
            "suggested_tp": tp,
            "suggested_sl": sl,
            "recent_candles": df_live[["close_time_utc", "open", "high", "low", "close", "volume"]].tail(6).to_dict("records"),
        }
    except Exception as exc:
        live_preview = {"error": str(exc)}

    return {
        "version": settings.VERSION,
        "simulation_only": True,
        "state": state,
        "metrics": {
            "equity_usdt": round(equity, 2),
            "net_return_pct": round(net_ret_pct, 2),
            "max_drawdown_pct": round(max_dd_pct, 2),
            "closed_trades": len(closed_orders),
            "win_rate_pct": round(win_rate_pct, 1) if win_rate_pct is not None else None,
            "total_fees_usdt": round(float(state["total_fees_usdt"]), 2),
            "total_slippage_usdt": round(float(state["total_slippage_usdt"]), 2),
        },
        "risk_settings": settings.RISK.to_dict(),
        "live_preview": live_preview,
        "decisions": decisions,
        "orders": orders,
        "errors": errors,
        "equity_curve": curve,
    }


@app.get("/api/benchmark")
def get_benchmark():
    global _te_benchmark_cache
    if _te_benchmark_cache is None:
        _te_benchmark_cache = run_te_benchmark(MODELS_DIR, settings.RISK)
    return _te_benchmark_cache


@app.post("/api/agent/start", dependencies=[Depends(require_gateway_api_key)])
def start_agent(req: CycleRequest):
    if req.symbol not in SUPPORTED_SYMBOLS:
        raise HTTPException(status_code=400, detail=f"Símbolo inválido: {req.symbol}")
    st = db.update_state(status="RUNNING", symbol=req.symbol, interval=req.interval)
    cycle_result = _run_live_cycle_sync(req.symbol, req.interval, ignore_status_check=False)
    return {"message": "Agente iniciado en modo Paper Trading.", "state": db.get_state(), "cycle": cycle_result}


@app.post("/api/agent/pause", dependencies=[Depends(require_gateway_api_key)])
def pause_agent():
    st = db.update_state(status="PAUSED")
    return {"message": "Agente pausado. Posición conservada sin nuevas órdenes.", "state": st}


@app.post("/api/agent/stop", dependencies=[Depends(require_gateway_api_key)])
def stop_agent():
    st = db.update_state(status="STOPPED")
    return {
        "message": "Agente DETENIDO: nuevas órdenes bloqueadas explícitamente; posición abierta conservada (no liquida automáticamente).",
        "state": st,
    }


@app.post("/api/agent/cycle", dependencies=[Depends(require_gateway_api_key)])
def run_single_cycle(req: CycleRequest):
    st = db.get_state()
    if st["status"] == "STOPPED":
        raise HTTPException(
            status_code=409,
            detail="El agente está DETENIDO. Pulsa Iniciar para reanudar antes de ejecutar nuevas operaciones.",
        )
    if st["status"] == "IDLE":
        db.update_state(status="PAUSED", symbol=req.symbol, interval=req.interval)
    return _run_live_cycle_sync(req.symbol, req.interval, ignore_status_check=False)


@app.post("/api/agent/replay", dependencies=[Depends(require_gateway_api_key)])
def run_replay_cycles(req: ReplayRequest):
    """
    Ejecuta >= 20 ciclos válidos identificados como REPLAY sobre datos históricos fuera de muestra (TE),
    separados explícitamente de la conexión LIVE con MEXC.
    """
    te_path = MODELS_DIR / "te_replay_btc_1d.csv"
    df_te = pd.read_csv(te_path)
    end_idx = min(len(df_te), req.start_offset + req.cycles)
    slice_df = df_te.iloc[max(0, end_idx - req.cycles):end_idx].copy().reset_index(drop=True)

    # Reiniciar cartera Paper en modo limpio para medir el replay trazable sin mezclar con LIVE
    db.reset_paper(symbol="BTCUSDT", interval="1d", clear_history=True)
    db.update_state(status="RUNNING")

    results = []
    for _, row in slice_df.iterrows():
        lags = row[ml_service.feature_cols].to_numpy(dtype=np.float32)
        y_hat = ml_service.predict_from_lags(lags)
        row_copy = row.copy()
        row_copy["close_time_utc"] = f"{str(row['date'])[:10]}T23:59:59Z"

        # En modo REPLAY con use_llm=True consulta Ollama en las filas de señal o cada ciclo; con False evalúa determinista rápido
        res = execute_trading_cycle(
            db=db,
            risk=settings.RISK,
            candle_row=row_copy,
            y_hat=y_hat,
            model_version=ml_service.model_version,
            mode="REPLAY",
            symbol="BTCUSDT",
            interval="1d",
            ollama_url=settings.OLLAMA_URL,
            ollama_model=settings.OLLAMA_MODEL,
            allow_real_trading=settings.ALLOW_REAL_TRADING,
            use_llm=req.use_llm,
        )
        results.append(res)

    db.update_state(status="PAUSED")
    return {
        "mode": "REPLAY",
        "cycles_executed": len(results),
        "te_window": f"{slice_df['date'].iloc[0][:10]} a {slice_df['date'].iloc[-1][:10]}",
        "final_state": db.get_state(),
    }


@app.post("/api/agent/reset-paper", dependencies=[Depends(require_gateway_api_key)])
def reset_paper_wallet(req: ResetRequest):
    st = db.reset_paper(symbol=req.symbol, interval=req.interval, clear_history=True)
    return {"message": "Cartera Paper reiniciada a capital inicial.", "state": st}


@app.post("/api/orders/real")
def block_real_orders():
    """Ruta explícitamente bloqueada: el agente rechaza cualquier intento de operar con dinero real."""
    db.log_error("real_order_attempt", "CRITICAL", "Intento de conexión a órdenes reales rechazado (HTTP 403).", True)
    raise HTTPException(
        status_code=403,
        detail="OPERACIONES REALES DESHABILITADAS: El agente opera exclusivamente en modo simulación (Paper Trading).",
    )
