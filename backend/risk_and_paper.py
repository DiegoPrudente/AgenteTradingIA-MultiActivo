from datetime import datetime, timezone
from typing import Any, Dict, Optional, Tuple
import pandas as pd

from .config import RiskSettings
from .database import TradingDatabase
from .llm_gateway import query_ollama_structured


def determine_rule_signal(
    row: pd.Series,
    y_hat: float,
    in_position: bool,
    entry_price: Optional[float],
    stop_loss: Optional[float],
    take_profit: Optional[float],
    risk: RiskSettings,
) -> Tuple[str, str, Optional[float], Optional[float]]:
    """
    Reglas explícitas de entrada, dirección (SOLO LONG) y salida coherentes con el backtest:
    - Entrada (BUY): solo si está en efectivo, y_hat > delta, EMA10 > EMA20 y RSI14 < 72.
    - Salida (SELL): solo si tiene posición y ocurre Stop Loss, Take Profit o invalidación
      (y_hat < 0 con EMA10 < EMA20).
    - Mantener (HOLD): conserva posición abierta o permanece en efectivo.
    """
    close_p = float(row["close"])
    low_p = float(row["low"])
    high_p = float(row["high"])
    ema10 = float(row["ema10"])
    ema20 = float(row["ema20"])
    rsi14 = float(row["rsi14"])

    if in_position:
        if stop_loss is not None and (low_p <= stop_loss or close_p <= stop_loss):
            return "SELL", "STOP_LOSS", take_profit, stop_loss
        if take_profit is not None and (high_p >= take_profit or close_p >= take_profit):
            return "SELL", "TAKE_PROFIT", take_profit, stop_loss
        if y_hat < 0.0 and ema10 < ema20:
            return "SELL", "INVALIDATION", take_profit, stop_loss
        return "HOLD", "MANTENER_POSICION", take_profit, stop_loss

    # En efectivo: evaluar condiciones estrictas de entrada LONG
    planned_tp = round(close_p * (1.0 + risk.take_profit_pct), 2)
    planned_sl = round(close_p * (1.0 - risk.stop_loss_pct), 2)

    if y_hat > risk.signal_threshold_delta and ema10 > ema20 and rsi14 < 72.0:
        return "BUY", "ENTRADA_LSTM_EMA", planned_tp, planned_sl
    return "HOLD", "PERMANECER_EN_EFECTIVO", planned_tp, planned_sl


def execute_trading_cycle(
    db: TradingDatabase,
    risk: RiskSettings,
    candle_row: pd.Series,
    y_hat: float,
    model_version: str,
    mode: str,
    symbol: str,
    interval: str,
    ollama_url: str,
    ollama_model: str,
    allow_real_trading: bool = False,
    ignore_status_check: bool = False,
    mock_llm_raw: Optional[str] = None,
    use_llm: bool = True,
) -> Dict[str, Any]:
    """
    Ejecuta un ciclo completo del agente:
    Observación cerrada -> Pronóstico LSTM -> Propuesta JSON Ollama -> Controles Deterministas -> Motor Paper -> SQLite.
    """
    if allow_real_trading:
        db.log_error("real_trading_blocked", "CRITICAL", "Intento de habilitar órdenes reales bloqueado.", True)
        raise PermissionError("Operaciones reales prohibidas: el agente opera exclusivamente en simulación.")

    state = db.get_state()
    candle_ts = str(candle_row["close_time_utc"])
    close_p = float(candle_row["close"])

    # Guardar vela cerrada auditada
    db.save_candle(
        symbol=symbol,
        interval=interval,
        close_time_utc=candle_ts,
        open_p=float(candle_row["open"]),
        high_p=float(candle_row["high"]),
        low_p=float(candle_row["low"]),
        close_p=close_p,
        volume=float(candle_row["volume"]),
        source=f"MEXC_{mode}",
    )

    # Idempotencia: no procesar dos veces la misma vela en el mismo modo
    if db.is_candle_already_processed(mode, symbol, interval, candle_ts):
        msg = f"Evento duplicado ignorado (idempotencia): vela {candle_ts} ({mode}) ya procesada."
        db.log_error("duplicate_candle", "INFO", msg, True)
        return {"skipped_duplicate": True, "message": msg, "state": state}

    # Actualizar inicio de día para límite de pérdida diaria
    candle_day = candle_ts[:10]
    cash = float(state["cash_usdt"])
    btc_qty = float(state["btc_qty"])
    equity_before = cash + btc_qty * close_p
    day_start_eq = float(state["day_start_equity"])
    if state["day_ref"] != candle_day:
        day_start_eq = equity_before
        db.update_state(day_ref=candle_day, day_start_equity=day_start_eq)

    in_position = btc_qty > 1e-10
    rule_sig, rule_reason, planned_tp, planned_sl = determine_rule_signal(
        row=candle_row,
        y_hat=y_hat,
        in_position=in_position,
        entry_price=state["entry_price"],
        stop_loss=state["stop_loss"],
        take_profit=state["take_profit"],
        risk=risk,
    )

    # Consultar a Ollama local (solo propone; nunca salta reglas deterministas)
    if use_llm:
        parsed_json, prompt, raw_resp, latency_ms, llm_err = query_ollama_structured(
            ollama_url=ollama_url,
            model_name=ollama_model,
            symbol=symbol,
            interval=interval,
            candle_close_time=candle_ts,
            close_price=close_p,
            y_hat=y_hat,
            ema10=float(candle_row["ema10"]),
            ema20=float(candle_row["ema20"]),
            rsi14=float(candle_row["rsi14"]),
            macd_hist=float(candle_row["macd_hist"]),
            rule_signal=rule_sig,
            in_position=in_position,
            suggested_tp=planned_tp,
            suggested_sl=planned_sl,
            mock_raw_override=mock_llm_raw,
        )
        if llm_err:
            db.log_error("llm_error", "WARNING", llm_err, True)
            llm_action = "HOLD"
            llm_reason = f"Fallback seguro a HOLD por falla/invalidez de LLM: {llm_err}"
            llm_json_str = None
        else:
            assert parsed_json is not None
            llm_action = parsed_json["accion"]
            llm_reason = parsed_json["justificacion"]
            import json
            llm_json_str = json.dumps(parsed_json, ensure_ascii=False)
    else:
        prompt = "[Modo sin LLM - Solo reglas y modelo LSTM]"
        raw_resp = ""
        latency_ms = 0.0
        llm_json_str = None
        llm_action = rule_sig
        llm_reason = f"Regla determinista directa ({rule_reason})"

    # =========================================================================
    # MOTOR DETERMINISTA DE RIESGO (El LLM NUNCA puede saltarse estos controles)
    # =========================================================================
    # En salidas por Stop Loss o Take Profit, la protección de riesgo tiene prioridad absoluta sobre la opinión del LLM.
    proposed_action = rule_sig if rule_reason in ("STOP_LOSS", "TAKE_PROFIT") else llm_action

    risk_approved = True
    risk_reason = "Controles de riesgo aprobados."
    final_action = proposed_action

    if not ignore_status_check and state["status"] == "STOPPED":
        risk_approved = False
        final_action = "REJECTED"
        risk_reason = "Agente DETENIDO por el usuario: nuevas órdenes bloqueadas (posición conservada)."
    elif proposed_action == "BUY":
        if in_position:
            risk_approved = False
            final_action = "REJECTED"
            risk_reason = "Bloqueo de riesgo: ya existe posición abierta (prohibido apalancarse)."
        elif (equity_before - day_start_eq) / day_start_eq <= -risk.max_daily_loss_pct:
            risk_approved = False
            final_action = "REJECTED"
            risk_reason = f"Bloqueo por pérdida diaria máxima (-{risk.max_daily_loss_pct*100:.1f}% alcanzada)."
        elif cash < 20.0:
            risk_approved = False
            final_action = "REJECTED"
            risk_reason = f"Saldo insuficiente para operar ({cash:.2f} USDT)."
        elif rule_sig != "BUY":
            # El LLM propuso comprar, pero la estrategia cuantitativa (y_hat > delta y EMA10 > EMA20) no confirma entrada
            risk_approved = False
            final_action = "HOLD"
            risk_reason = f"Propuesta LLM BUY vetada: sin confirmación de regla LSTM/EMA ({rule_reason})."
    elif proposed_action == "SELL":
        if not in_position:
            risk_approved = False
            final_action = "REJECTED"
            risk_reason = "Bloqueo de riesgo: prohibidas ventas en corto o posiciones negativas (btc_qty = 0)."
    else:  # HOLD
        final_action = "HOLD"
        risk_reason = "Mantener posición abierta sin costo." if in_position else "Permanecer en efectivo sin exposición."

    if not risk_approved:
        db.log_error("risk_rejection", "WARNING", risk_reason, True)

    # =========================================================================
    # EJECUCIÓN EN MOTOR PAPER CON COMISIONES Y DESLIZAMIENTO (SLIPPAGE)
    # =========================================================================
    now_utc = datetime.now(timezone.utc).isoformat()
    order_to_insert: Optional[Dict[str, Any]] = None
    equity_after = equity_before

    if risk_approved and final_action == "BUY":
        max_alloc = equity_before * risk.max_position_pct
        gross_usdt = min(cash, max_alloc)
        if gross_usdt < 20.0:
            risk_approved = False
            final_action = "REJECTED"
            risk_reason = f"Saldo/tamaño insuficiente ({gross_usdt:.2f} USDT)."
        else:
            exec_price = close_p * (1.0 + risk.slippage_rate)
            slippage_usdt = (exec_price - close_p) * ((gross_usdt / (1.0 + risk.commission_rate)) / exec_price)
            net_invested = gross_usdt / (1.0 + risk.commission_rate)
            commission_usdt = gross_usdt - net_invested
            qty_bought = net_invested / exec_price

            tp_price = round(exec_price * (1.0 + risk.take_profit_pct), 2)
            sl_price = round(exec_price * (1.0 - risk.stop_loss_pct), 2)

            cash -= gross_usdt
            if abs(cash) < 1e-8:
                cash = 0.0
            btc_qty += qty_bought
            equity_after = cash + btc_qty * close_p

            order_to_insert = {
                "created_utc": now_utc,
                "mode": mode,
                "symbol": symbol,
                "interval": interval,
                "candle_close_time": candle_ts,
                "side": "BUY",
                "qty_btc": round(qty_bought, 8),
                "exec_price": round(exec_price, 2),
                "gross_usdt": round(gross_usdt, 2),
                "commission_usdt": round(commission_usdt, 4),
                "slippage_usdt": round(slippage_usdt, 4),
                "stop_loss": sl_price,
                "take_profit": tp_price,
                "close_reason": rule_reason,
                "realized_pnl_usdt": None,
            }
            db.update_state(
                cash_usdt=cash,
                btc_qty=btc_qty,
                entry_price=round(exec_price, 2),
                stop_loss=sl_price,
                take_profit=tp_price,
                total_fees_usdt=float(state["total_fees_usdt"]) + commission_usdt,
                total_slippage_usdt=float(state["total_slippage_usdt"]) + slippage_usdt,
            )

    elif risk_approved and final_action == "SELL":
        exec_price = close_p * (1.0 - risk.slippage_rate)
        gross_usdt = btc_qty * exec_price
        slippage_usdt = btc_qty * (close_p - exec_price)
        commission_usdt = gross_usdt * risk.commission_rate
        net_received = gross_usdt - commission_usdt

        entry_p = float(state["entry_price"] or close_p)
        realized_pnl = net_received - (btc_qty * entry_p)
        qty_sold = btc_qty

        cash += net_received
        btc_qty = 0.0
        equity_after = cash

        order_to_insert = {
            "created_utc": now_utc,
            "mode": mode,
            "symbol": symbol,
            "interval": interval,
            "candle_close_time": candle_ts,
            "side": "SELL",
            "qty_btc": round(qty_sold, 8),
            "exec_price": round(exec_price, 2),
            "gross_usdt": round(gross_usdt, 2),
            "commission_usdt": round(commission_usdt, 4),
            "slippage_usdt": round(slippage_usdt, 4),
            "stop_loss": state["stop_loss"],
            "take_profit": state["take_profit"],
            "close_reason": rule_reason if rule_reason in ("STOP_LOSS", "TAKE_PROFIT", "INVALIDATION") else "LLM_EXIT",
            "realized_pnl_usdt": round(realized_pnl, 2),
        }
        db.update_state(
            cash_usdt=cash,
            btc_qty=0.0,
            entry_price=None,
            stop_loss=None,
            take_profit=None,
            total_fees_usdt=float(state["total_fees_usdt"]) + commission_usdt,
            total_slippage_usdt=float(state["total_slippage_usdt"]) + slippage_usdt,
        )

    decision_id = db.insert_decision({
        "created_utc": now_utc,
        "mode": mode,
        "symbol": symbol,
        "interval": interval,
        "candle_close_time": candle_ts,
        "close_price": round(close_p, 2),
        "y_hat": round(y_hat, 6),
        "model_version": model_version,
        "ema10": round(float(candle_row["ema10"]), 2),
        "ema20": round(float(candle_row["ema20"]), 2),
        "rsi14": round(float(candle_row["rsi14"]), 2),
        "macd_hist": round(float(candle_row["macd_hist"]), 4),
        "rule_signal": rule_sig,
        "llm_prompt": prompt,
        "llm_raw_response": raw_resp,
        "llm_parsed_json": llm_json_str,
        "llm_action": llm_action,
        "llm_reason": llm_reason,
        "llm_latency_ms": latency_ms,
        "risk_approved": 1 if risk_approved else 0,
        "risk_reason": risk_reason,
        "final_action": final_action,
        "equity_before": round(equity_before, 2),
        "equity_after": round(equity_after, 2),
    })

    if order_to_insert is not None:
        order_to_insert["decision_id"] = decision_id
        db.insert_order(order_to_insert)

    new_state = db.update_state(
        last_candle_ts=candle_ts,
        total_cycles=int(state["total_cycles"]) + 1,
    )

    return {
        "skipped_duplicate": False,
        "decision_id": decision_id,
        "final_action": final_action,
        "risk_approved": risk_approved,
        "risk_reason": risk_reason,
        "order": order_to_insert,
        "state": new_state,
    }
