import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
import requests
from fastapi.testclient import TestClient

from backend.config import MODELS_DIR, RiskSettings, settings
from backend.database import TradingDatabase
from backend.llm_gateway import query_ollama_structured, verify_local_endpoint
from backend.main import app
from backend.mexc_client import MarketDataError, compute_indicators, fetch_closed_mexc_candles
from backend.ml_service import MLModelService
from backend.risk_and_paper import execute_trading_cycle


@pytest.fixture()
def isolated_env(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "AGENT_API_KEY", "test-secret-key-local")
    db_file = tmp_path / "test_paper.sqlite"
    test_db = TradingDatabase(
        db_path=db_file,
        initial_capital=50000.0,
        default_symbol="BTCUSDT",
        default_interval="1d",
    )
    ml = MLModelService(MODELS_DIR)
    df_te = pd.read_csv(MODELS_DIR / "te_replay_btc_1d.csv")
    df_te["close_time_utc"] = df_te["date"].astype(str).str[:10] + "T23:59:59Z"
    return test_db, ml, df_te, db_file


def test_1_mexc_api_rate_limit_and_timeout():
    class FakeResp:
        status_code = 429
        def raise_for_status(self):
            raise requests.HTTPError("429 Too Many Requests")

    with patch("backend.mexc_client.requests.get", return_value=FakeResp()):
        with patch("backend.mexc_client.time.sleep", return_value=None):
            with pytest.raises(MarketDataError, match="429"):
                fetch_closed_mexc_candles("BTCUSDT", "1d", max_retries=2)


def test_2_stale_and_open_candle_rejected():
    now_ms = 1_796_000_000_000
    stale_ms = now_ms - (5 * 86400 * 1000)  # 5 días de atraso
    fake_klines = [
        [stale_ms - (40 - i) * 86400_000, "65000", "65500", "64800", "65100", "100", stale_ms - (40 - i) * 86400_000 + 86399_000]
        for i in range(41)
    ]
    # Agregar una vela aún abierta al final (close > now_ms) que debe descartarse
    fake_klines.append([now_ms, "65100", "66000", "65000", "65800", "50", now_ms + 3600_000])

    class FakeResp:
        status_code = 200
        def raise_for_status(self): pass
        def json(self): return fake_klines

    with patch("backend.mexc_client.requests.get", return_value=FakeResp()):
        with pytest.raises(MarketDataError, match="Dato atrasado"):
            fetch_closed_mexc_candles(
                "BTCUSDT", "1d", max_data_age_seconds=3600, now_ms=now_ms
            )


def test_3_ollama_stopped_safe_fallback(isolated_env):
    test_db, ml, df_te, _ = isolated_env
    row = df_te.iloc[0]
    y_hat = ml.predict_from_lags(row[ml.feature_cols].to_numpy(dtype=np.float32))

    with patch("backend.llm_gateway.requests.post", side_effect=requests.ConnectionError("Connection refused")):
        res = execute_trading_cycle(
            db=test_db,
            risk=RiskSettings(),
            candle_row=row,
            y_hat=y_hat,
            model_version=ml.model_version,
            mode="REPLAY",
            symbol="BTCUSDT",
            interval="1d",
            ollama_url="http://localhost:11434/api/generate",
            ollama_model="llama3.2",
            use_llm=True,
        )
    assert res["final_action"] == "HOLD"
    errs = test_db.get_errors()
    assert any(e["scenario"] == "llm_error" for e in errs)
    assert verify_local_endpoint("https://api.openai.com/v1/chat") is False


def test_4_invalid_json_and_disallowed_symbol_from_llm(isolated_env):
    test_db, ml, df_te, _ = isolated_env
    row = df_te.iloc[0]
    ts = str(row["close_time_utc"])

    # JSON malformado
    parsed, _, _, _, err1 = query_ollama_structured(
        "http://localhost:11434/api/generate", "llama3.2", "BTC-USD", "1d",
        ts, 65000.0, 0.003, 65100.0, 64800.0, 55.0, 10.0, "BUY", False, 67000.0, 63700.0,
        mock_raw_override="esto no es json válido",
    )
    assert parsed is None and "JSON inválido" in err1

    # Símbolo no permitido / intento de inyección
    bad_symbol_json = json.dumps({
        "accion": "BUY",
        "simbolo": "DOGEUSDT",
        "fecha_vela": ts,
        "justificacion": "Cambio de simbolo no autorizado",
    })
    parsed2, _, _, _, err2 = query_ollama_structured(
        "http://localhost:11434/api/generate", "llama3.2", "BTC-USD", "1d",
        ts, 65000.0, 0.003, 65100.0, 64800.0, 55.0, 10.0, "BUY", False, 67000.0, 63700.0,
        mock_raw_override=bad_symbol_json,
    )
    assert parsed2 is None and ("fuera del universo permitido" in err2 or "Símbolo devuelto" in err2)


def test_5_invalid_gateway_api_key_and_real_orders_blocked(monkeypatch):
    monkeypatch.setattr(settings, "AGENT_API_KEY", "clave-privada-123")
    client = TestClient(app)

    r_missing = client.post("/api/agent/stop")
    assert r_missing.status_code == 401

    r_wrong = client.post("/api/agent/stop", headers={"X-API-Key": "clave-falsa"})
    assert r_wrong.status_code == 401

    r_real = client.post("/api/orders/real")
    assert r_real.status_code == 403
    assert "DESHABILITADAS" in r_real.json()["detail"]


def test_6_insufficient_balance_and_no_short_selling(isolated_env):
    test_db, ml, df_te, _ = isolated_env
    row = df_te.iloc[0]
    ts = str(row["close_time_utc"])

    # Intentar SELL cuando btc_qty == 0 (venta en corto prohibida)
    sell_json = json.dumps({"accion": "SELL", "simbolo": "BTC-USD", "fecha_vela": ts, "justificacion": "Intento de corto."})
    res_short = execute_trading_cycle(
        db=test_db, risk=RiskSettings(), candle_row=row, y_hat=-0.004,
        model_version=ml.model_version, mode="REPLAY", symbol="BTC-USD", interval="1d",
        ollama_url="http://localhost:11434/api/generate", ollama_model="llama3.2",
        mock_llm_raw=sell_json, use_llm=True,
    )
    assert res_short["risk_approved"] is False
    assert res_short["final_action"] == "REJECTED"
    assert "corto" in res_short["risk_reason"].lower()

    # Intentar BUY con saldo insuficiente (<20 USDT)
    test_db.update_state(cash_usdt=5.0)
    row2 = df_te.iloc[1].copy()
    row2["ema10"] = float(row2["close"]) + 500
    row2["ema20"] = float(row2["close"]) - 500
    row2["rsi14"] = 55.0
    ts2 = str(row2["close_time_utc"])
    buy_json = json.dumps({"accion": "BUY", "simbolo": "BTC-USD", "fecha_vela": ts2, "justificacion": "Senal alcista."})
    res_cash = execute_trading_cycle(
        db=test_db, risk=RiskSettings(signal_threshold_delta=-1.0), candle_row=row2, y_hat=0.005,
        model_version=ml.model_version, mode="REPLAY", symbol="BTC-USD", interval="1d",
        ollama_url="http://localhost:11434/api/generate", ollama_model="llama3.2",
        mock_llm_raw=buy_json, use_llm=True,
    )
    assert res_cash["risk_approved"] is False
    assert res_cash["final_action"] == "REJECTED"
    assert "Saldo insuficiente" in res_cash["risk_reason"]


def test_7_and_8_duplicate_candle_idempotency_and_backend_restart(isolated_env):
    test_db, ml, df_te, db_file = isolated_env
    # Forzar una señal BUY válida en la primera vela
    row = df_te.iloc[0].copy()
    row["ema10"] = float(row["close"]) + 500
    row["ema20"] = float(row["close"]) - 500
    row["rsi14"] = 52.0
    ts = str(row["close_time_utc"])
    buy_json = json.dumps({"accion": "BUY", "simbolo": "BTC-USD", "fecha_vela": ts, "justificacion": "Compra valida."})

    res1 = execute_trading_cycle(
        db=test_db, risk=RiskSettings(signal_threshold_delta=0.0001), candle_row=row, y_hat=0.005,
        model_version=ml.model_version, mode="REPLAY", symbol="BTC-USD", interval="1d",
        ollama_url="http://localhost:11434/api/generate", ollama_model="llama3.2",
        mock_llm_raw=buy_json, use_llm=True,
    )
    assert res1["final_action"] == "BUY"
    assert len(test_db.get_orders()) == 1

    # Re-enviar la MISMA vela -> debe ignorarse por idempotencia
    res_dup = execute_trading_cycle(
        db=test_db, risk=RiskSettings(signal_threshold_delta=0.0001), candle_row=row, y_hat=0.005,
        model_version=ml.model_version, mode="REPLAY", symbol="BTC-USD", interval="1d",
        ollama_url="http://localhost:11434/api/generate", ollama_model="llama3.2",
        mock_llm_raw=buy_json, use_llm=True,
    )
    assert res_dup["skipped_duplicate"] is True
    assert len(test_db.get_orders()) == 1

    # Simular reinicio del backend creando nueva instancia apuntando al mismo SQLite
    restarted_db = TradingDatabase(db_path=db_file, initial_capital=50000.0, default_symbol="BTCUSDT", default_interval="1d")
    restored_state = restarted_db.get_state()
    assert restored_state["btc_qty"] > 0
    assert restored_state["last_candle_ts"] == ts

    res_after_restart = execute_trading_cycle(
        db=restarted_db, risk=RiskSettings(signal_threshold_delta=0.0001), candle_row=row, y_hat=0.005,
        model_version=ml.model_version, mode="REPLAY", symbol="BTC-USD", interval="1d",
        ollama_url="http://localhost:11434/api/generate", ollama_model="llama3.2",
        mock_llm_raw=buy_json, use_llm=True,
    )
    assert res_after_restart["skipped_duplicate"] is True
    assert len(restarted_db.get_orders()) == 1


def test_9_stop_button_blocks_new_orders_and_preserves_state(isolated_env):
    test_db, ml, df_te, _ = isolated_env
    test_db.update_state(status="STOPPED")
    row = df_te.iloc[0].copy()
    row["ema10"] = float(row["close"]) + 500
    row["ema20"] = float(row["close"]) - 500
    ts = str(row["close_time_utc"])
    buy_json = json.dumps({"accion": "BUY", "simbolo": "BTCUSDT", "fecha_vela": ts, "justificacion": "Compra."})

    res = execute_trading_cycle(
        db=test_db, risk=RiskSettings(signal_threshold_delta=0.0001), candle_row=row, y_hat=0.005,
        model_version=ml.model_version, mode="REPLAY", symbol="BTCUSDT", interval="1d",
        ollama_url="http://localhost:11434/api/generate", ollama_model="llama3.2",
        mock_llm_raw=buy_json, use_llm=True,
    )
    assert res["risk_approved"] is False
    assert res["final_action"] == "REJECTED"
    assert "DETENIDO" in res["risk_reason"]


def test_25_valid_replay_cycles_on_te(isolated_env):
    test_db, ml, df_te, _ = isolated_env
    test_db.update_state(status="RUNNING")
    slice_25 = df_te.tail(25).reset_index(drop=True)

    for _, row in slice_25.iterrows():
        lags = row[ml.feature_cols].to_numpy(dtype=np.float32)
        y_hat = ml.predict_from_lags(lags)
        execute_trading_cycle(
            db=test_db, risk=RiskSettings(), candle_row=row, y_hat=y_hat,
            model_version=ml.model_version, mode="REPLAY", symbol="BTCUSDT", interval="1d",
            ollama_url="http://localhost:11434/api/generate", ollama_model="llama3.2",
            use_llm=False,
        )

    decisions = test_db.get_decisions(limit=50, mode="REPLAY")
    assert len(decisions) == 25
    assert test_db.get_state()["cash_usdt"] >= 0
    assert test_db.get_state()["btc_qty"] >= 0