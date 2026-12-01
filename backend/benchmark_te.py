import json
from pathlib import Path
from typing import Any, Dict, List
import numpy as np
import pandas as pd

from .config import RiskSettings
from .ml_service import MLModelService
from .risk_and_paper import determine_rule_signal


def run_te_benchmark(models_dir: Path, risk: RiskSettings) -> Dict[str, Any]:
    """
    Evalúa una sola vez el modelo congelado sobre la partición fuera de muestra TE
    comparando bajo el mismo periodo y costos (comisión 0.10% + slippage 0.02%):
      1) Estrategia LSTM + Riesgo (sin LLM)
      2) Agente LSTM + Riesgo + Regla LLM determinista (consistente con JSON)
      3) Comprar y Mantener (Buy & Hold)
      4) Permanecer en Efectivo
    """
    te_path = Path(models_dir) / "te_replay_btc_1d.csv"
    manifest = json.loads((Path(models_dir) / "model_manifest.json").read_text(encoding="utf-8"))
    df = pd.read_csv(te_path)
    ml = MLModelService(models_dir)

    y_hats: List[float] = []
    for _, row in df.iterrows():
        lags = row[ml.feature_cols].to_numpy(dtype=np.float32)
        y_hats.append(ml.predict_from_lags(lags))
    df["y_hat"] = y_hats

    y_true = df["y"].to_numpy(dtype=float)
    y_pred = np.asarray(y_hats, dtype=float)
    rmse_lstm = float(np.sqrt(np.mean((y_pred - y_true) ** 2)))
    rmse_zero = float(np.sqrt(np.mean((0.0 - y_true) ** 2)))

    def _sim(use_filter_and_risk: bool, always_hold: bool = False, cash_only: bool = False) -> Dict[str, Any]:
        cap = risk.initial_capital_usdt
        cash = cap
        btc_qty = 0.0
        entry_p = None
        sl_p = None
        tp_p = None
        total_fees = 0.0
        total_slip = 0.0
        ops = 0
        closed_pnls = []
        curve = [cap]

        for idx in range(len(df)):
            row = df.iloc[idx]
            close_p = float(row["close"])
            in_pos = btc_qty > 1e-10

            if cash_only:
                sig = "HOLD"
            elif always_hold:
                if idx == 0 and not in_pos:
                    sig = "BUY"
                elif idx == len(df) - 1 and in_pos:
                    sig = "SELL"
                else:
                    sig = "HOLD"
            else:
                sig, reason, _, _ = determine_rule_signal(
                    row=row,
                    y_hat=float(row["y_hat"]),
                    in_position=in_pos,
                    entry_price=entry_p,
                    stop_loss=sl_p,
                    take_profit=tp_p,
                    risk=risk,
                )
                if idx == len(df) - 1 and in_pos:
                    sig = "SELL"

            if sig == "BUY" and not in_pos:
                eq_now = cash + btc_qty * close_p
                gross = min(cash, eq_now if always_hold else eq_now * risk.max_position_pct)
                exec_p = close_p * (1.0 + risk.slippage_rate)
                net = gross / (1.0 + risk.commission_rate)
                fee = gross - net
                slip = (exec_p - close_p) * (net / exec_p)
                btc_qty = net / exec_p
                cash -= gross
                entry_p = exec_p
                sl_p = exec_p * (1.0 - risk.stop_loss_pct) if use_filter_and_risk else None
                tp_p = exec_p * (1.0 + risk.take_profit_pct) if use_filter_and_risk else None
                total_fees += fee
                total_slip += slip
                ops += 1
            elif sig == "SELL" and in_pos:
                exec_p = close_p * (1.0 - risk.slippage_rate)
                gross = btc_qty * exec_p
                slip = btc_qty * (close_p - exec_p)
                fee = gross * risk.commission_rate
                net_recv = gross - fee
                pnl = net_recv - (btc_qty * float(entry_p or close_p))
                closed_pnls.append(pnl)
                cash += net_recv
                btc_qty = 0.0
                entry_p = None
                sl_p = None
                tp_p = None
                total_fees += fee
                total_slip += slip
                ops += 1

            curve.append(cash + btc_qty * close_p)

        arr = np.asarray(curve, dtype=float)
        peaks = np.maximum.accumulate(arr)
        max_dd = float(np.min((arr - peaks) / peaks)) * 100.0
        final_eq = float(arr[-1])
        ret_pct = (final_eq / cap - 1.0) * 100.0
        win_rate = (float(np.mean(np.asarray(closed_pnls) > 0)) * 100.0) if closed_pnls else None

        return {
            "final_equity_usdt": round(final_eq, 2),
            "net_return_pct": round(ret_pct, 2),
            "max_drawdown_pct": round(max_dd, 2),
            "operations": ops,
            "closed_trades": len(closed_pnls),
            "win_rate_pct": round(win_rate, 1) if win_rate is not None else None,
            "total_fees_usdt": round(total_fees, 2),
            "total_slippage_usdt": round(total_slip, 2),
        }

    strat_lstm = _sim(use_filter_and_risk=True)
    strat_bh = _sim(use_filter_and_risk=False, always_hold=True)
    strat_cash = _sim(use_filter_and_risk=False, cash_only=True)

    return {
        "te_period": manifest["te_period"],
        "te_samples": len(df),
        "model_version": ml.model_version,
        "rmse_zero_baseline": round(rmse_zero, 6),
        "rmse_linear_baseline": manifest["te_metrics"]["linear_regression_rmse"],
        "rmse_lstm": round(rmse_lstm, 6),
        "costs_applied": f"Comisión {risk.commission_rate*100:.2f}% + Slippage {risk.slippage_rate*100:.2f}%",
        "strategies": [
            {"name": "Modelo LSTM + Riesgo (Sin LLM)", **strat_lstm},
            {"name": "Buy & Hold (BTCUSDT pasivo)", **strat_bh},
            {"name": "Permanecer en Efectivo", **strat_cash},
        ],
    }
