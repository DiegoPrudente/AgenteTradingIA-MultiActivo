import json
import re
import time
from typing import Any, Dict, Optional, Tuple
from urllib.parse import urlparse
import requests

from .config import SELECTED_TICKERS


ALLOWED_ACTIONS = {"BUY", "HOLD", "SELL"}


class LlmGatewayError(RuntimeError):
    """Error controlado en la consulta o validación JSON del LLM Local."""


def verify_local_endpoint(url: str) -> bool:
    try:
        parsed = urlparse(url)
        return parsed.hostname in ("localhost", "127.0.0.1")
    except Exception:
        return False


def build_sanitized_prompt(
    symbol: str,
    interval: str,
    candle_close_time: str,
    close_price: float,
    y_hat: float,
    ema10: float,
    ema20: float,
    rsi14: float,
    macd_hist: float,
    rule_signal: str,
    in_position: bool,
    suggested_tp: Optional[float],
    suggested_sl: Optional[float],
) -> str:
    pos_text = "POSICION_ABIERTA_LONG" if in_position else "EN_EFECTIVO_SIN_POSICION"
    prompt = (
        "Eres el módulo asesor de un agente de trading en modo SIMULACION (Paper Trading, SOLO LONG, sin cortos ni apalancamiento).\n"
        "REGLAS ESTRICTAS:\n"
        "1. Responde UNICAMENTE con un objeto JSON válido con estas 4 claves exactas: accion, simbolo, fecha_vela, justificacion.\n"
        "2. 'accion' solo puede ser 'BUY', 'HOLD' o 'SELL'.\n"
        "3. 'simbolo' debe ser exactamente '" + symbol + "' y 'fecha_vela' exactamente '" + candle_close_time + "'.\n"
        "4. Nunca inventes precios ni asumas que puedes saltarte los límites de riesgo.\n\n"
        "DATOS NUMERICOS PUBLICOS DE LA VELA CERRADA (sin credenciales ni llaves):\n"
        f"- simbolo: {symbol}\n"
        f"- intervalo: {interval}\n"
        f"- fecha_vela: {candle_close_time}\n"
        f"- cierre: {close_price:.2f} USDT\n"
        f"- pronostico_lstm_y_hat: {y_hat:+.6f}\n"
        f"- ema10: {ema10:.2f} | ema20: {ema20:.2f}\n"
        f"- rsi14: {rsi14:.2f} | macd_hist: {macd_hist:.4f}\n"
        f"- estado_cartera: {pos_text}\n"
        f"- senal_regla_determinista: {rule_signal}\n"
        f"- tp_calculado: {suggested_tp if suggested_tp else 'N/A'} | sl_calculado: {suggested_sl if suggested_sl else 'N/A'}\n\n"
        'Ejemplo de salida esperada: {"accion": "HOLD", "simbolo": "' + symbol + '", "fecha_vela": "' + candle_close_time + '", "justificacion": "Explicacion breve basada en los datos."}'
    )

    # Guardia anti-fuga de credenciales hacia la IA
    secret_patterns = [r"mx0v[a-zA-Z0-9]+", r"MEXC_SECRET_KEY\s*=", r"MEXC_API_KEY\s*="]
    for pat in secret_patterns:
        if re.search(pat, prompt):
            raise LlmGatewayError("Bloqueo de seguridad: se detectó un patrón de credencial en el prompt hacia la IA.")
    return prompt


def parse_and_validate_llm_json(raw_text: str, expected_symbol: str, expected_candle_ts: str) -> Dict[str, Any]:
    """Extrae y valida estrictamente el JSON devuelto por Ollama."""
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?", "", cleaned).strip()
        cleaned = re.sub(r"```$", "", cleaned).strip()

    match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
    json_candidate = match.group(0) if match else cleaned

    try:
        parsed = json.loads(json_candidate)
    except Exception as exc:
        raise LlmGatewayError(f"JSON inválido recibido del LLM: {exc}") from exc

    if not isinstance(parsed, dict):
        raise LlmGatewayError("La respuesta del LLM no es un objeto JSON.")

    accion = str(parsed.get("accion", "")).strip().upper()
    simbolo = str(parsed.get("simbolo", "")).strip().upper()
    fecha_vela = str(parsed.get("fecha_vela", "")).strip()
    justificacion = str(parsed.get("justificacion", "")).strip()

    if accion not in ALLOWED_ACTIONS:
        raise LlmGatewayError(f"Acción no permitida por el contrato: '{accion}'. Permitidas: {sorted(ALLOWED_ACTIONS)}")
    if simbolo not in SELECTED_TICKERS:
        raise LlmGatewayError(f"Símbolo '{simbolo}' fuera del universo permitido: {SELECTED_TICKERS}.")
    if simbolo != expected_symbol:
        raise LlmGatewayError(f"Símbolo devuelto ('{simbolo}') no coincide con el activo consultado ('{expected_symbol}').")
    if fecha_vela != expected_candle_ts:
        raise LlmGatewayError(f"Fecha de vela ('{fecha_vela}') no coincide con la vela cerrada ('{expected_candle_ts}').")
    if len(justificacion) < 5:
        raise LlmGatewayError("Justificación vacía o insuficiente en el JSON del LLM.")

    return {
        "accion": accion,
        "simbolo": simbolo,
        "fecha_vela": fecha_vela,
        "justificacion": justificacion,
    }


def query_ollama_structured(
    ollama_url: str,
    model_name: str,
    symbol: str,
    interval: str,
    candle_close_time: str,
    close_price: float,
    y_hat: float,
    ema10: float,
    ema20: float,
    rsi14: float,
    macd_hist: float,
    rule_signal: str,
    in_position: bool,
    suggested_tp: Optional[float],
    suggested_sl: Optional[float],
    timeout_sec: int = 75,
    mock_raw_override: Optional[str] = None,
) -> Tuple[Optional[Dict[str, Any]], str, str, float, Optional[str]]:
    """
    Consulta exclusivamente a Ollama local exigiendo salida JSON estructurada.
    Retorna: (parsed_json | None, prompt, raw_response, latency_ms, error_msg | None)
    """
    if not verify_local_endpoint(ollama_url):
        raise LlmGatewayError(f"Endpoint rechazado: '{ollama_url}' no es local (solo localhost / 127.0.0.1).")

    prompt = build_sanitized_prompt(
        symbol=symbol,
        interval=interval,
        candle_close_time=candle_close_time,
        close_price=close_price,
        y_hat=y_hat,
        ema10=ema10,
        ema20=ema20,
        rsi14=rsi14,
        macd_hist=macd_hist,
        rule_signal=rule_signal,
        in_position=in_position,
        suggested_tp=suggested_tp,
        suggested_sl=suggested_sl,
    )

    t0 = time.perf_counter()
    raw_text = ""

    if mock_raw_override is not None:
        raw_text = mock_raw_override
    else:
        try:
            resp = requests.post(
                ollama_url,
                json={
                    "model": model_name,
                    "prompt": prompt,
                    "format": "json",
                    "stream": False,
                    "options": {"num_predict": 140, "temperature": 0.1},
                },
                timeout=timeout_sec,
            )
            resp.raise_for_status()
            body = resp.json()
            raw_text = str(body.get("response", "")).strip()
        except Exception as exc:
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            return None, prompt, "", latency_ms, f"Ollama local no disponible o sin respuesta: {exc}"

    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    try:
        parsed = parse_and_validate_llm_json(raw_text, symbol, candle_close_time)
        return parsed, prompt, raw_text, latency_ms, None
    except LlmGatewayError as exc:
        return None, prompt, raw_text, latency_ms, str(exc)
    