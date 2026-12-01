# 🤖 Agente de Trading IA — Simulador Paper + LSTM + Ollama Local (`v0.2.0`)

![Version](https://img.shields.io/badge/Versi%C3%B3n-v0.2.0-blue?style=for-the-badge)
![Frontend](https://img.shields.io/badge/UI-Vue_3_%2B_Vite_%2B_TypeScript-42b883?style=for-the-badge)
![Backend](https://img.shields.io/badge/Backend-FastAPI_%2B_SQLite-009688?style=for-the-badge)
![ML](https://img.shields.io/badge/Modelo-LSTM_PyTorch_(v1.0--cap8)-ee4c2c?style=for-the-badge)
![AI](https://img.shields.io/badge/IA-Ollama_Local_JSON_(llama3.2)-FF6F00?style=for-the-badge)
![Security](https://img.shields.io/badge/Modo-Solo_Simulaci%C3%B3n_(Zero_Real_Orders)-success?style=for-the-badge)

**Universidad Iberoamericana León | Ciencia de Datos aplicada a la Economía**  
**Autor:** Eduardo Camacho (`BotCienciaDatos` — Corte **`v0.2.0`**)  
**Estado:** 100% Simulación (*Paper Trading*) — **Órdenes reales explícitamente bloqueadas (`HTTP 403`)**

---

## 📸 1. Pantallas de la Aplicación Funcionando

### Panel Principal: Señal de Entrada/Salida, Cartera Paper y Dictamen JSON de Ollama Local
![Dashboard Principal del Agente de Trading IA](./docs/captura_dashboard_principal.png)

### Ejecución de Simulador Paper (`Replay TE` + `MEXC Live`): Órdenes, Comisiones, Slippage y PnL
![Órdenes Paper y Auditoría](./docs/captura_ordenes_paper.png)

---

## 🛠️ 2. Arquitectura Separada y Tecnologías Aplicadas (`v0.2.0`)

El sistema separa estrictamente la interfaz de usuario, el servidor autenticado, el modelo de aprendizaje profundo, el LLM local, los controles de riesgo y el simulador *Paper*:

```mermaid
flowchart LR
    UI["Frontend: Vue 3 + Vite + TypeScript"] -->|X-API-Key en memoria| API["Backend: Python FastAPI (127.0.0.1:8000)"]
    MEXC["MEXC API Pública (/api/v3/klines - Sin llaves)"] -->|Solo velas cerradas| API
    API -->|20 rezagos sin fuga| LSTM["Modelo LSTM PyTorch + StandardScaler (TR)"]
    API -->|Prompt sanitizado JSON| OLL["Ollama Local (localhost:11434 - llama3.2)"]
    LSTM --> RISK["Motor Determinista de Riesgo (TP/SL/Exposición/Pérdida Diaria)"]
    OLL -->|Solo propone JSON| RISK
    RISK -->|Aprobado/Rechazado| PAPER["Simulador Paper (Comisión 0.10% + Slippage 0.02%)"]
    PAPER --> DB["SQLite Persistente (agent_paper.sqlite)"]
    REAL["POST /api/orders/real"] -. "BLOQUEADO HTTP 403" .-> API
```

| Componente | Tecnología Aplicada | Versión / Archivo | Responsabilidad y Seguridad |
| :--- | :--- | :--- | :--- |
| **Interfaz Gráfica (UI)** | **Vue 3 + Vite + TypeScript** | `src/App.vue`, `src/services/agentApi.ts` | Controles Iniciar/Pausar/Detener, señal en vivo, métricas Paper y tablas reconstruibles. **No contiene secretos ni variables `VITE_*` sensibles.** |
| **Servidor / Gateway** | **Python + FastAPI + Uvicorn** | `backend/main.py`, `backend/config.py` | Autentica el control del agente y acceso al gateway LLM con `AGENT_API_KEY` (`.env` local). Rechaza órdenes reales (`403`). |
| **Modelo Predictivo ML** | **PyTorch (`LSTM`) + `scikit-learn`** | `models/mejor_lstm_cfg1_h32_lr1e-3_seed42.pt`, `models/scaler_TR_cap8.joblib` | Predice rendimiento a 1 periodo (`y_hat`) usando los últimos 20 rendimientos de velas **cerradas**, con `StandardScaler` ajustado solo en `TR`. |
| **IA Asesora Local** | **Ollama (`llama3.2`)** | `backend/llm_gateway.py` | Consume exclusivamente `http://localhost:11434/api/generate` en formato **JSON estricto** (`accion`, `simbolo`, `fecha_vela`, `justificacion`). Cero API Keys en prompts. |
| **Broker / Datos** | **MEXC API Pública + Modo Paper** | `backend/mexc_client.py`, `backend/risk_and_paper.py` | Descarga velas públicas cerradas (reintentos ante HTTP 429, descarte de vela abierta y control de atraso). Ejecuta solo en cartera virtual. |
| **Persistencia** | **SQLite** | `backend/database.py` | Tablas `agent_state`, `candles`, `decisions`, `orders_paper` y `error_logs`. Idempotencia por vela y recuperación tras reinicio sin duplicar órdenes. |

---

## 🛡️ 3. Estrategia Financiera, Reglas de Operación y Control de Riesgo

### 3.1 Justificación de operar **SOLO LONG / Efectivo**
Tanto la evaluación histórica previa (**Capítulo 9 — `Avance3_DL_Finanzas.ipynb`**) como las restricciones de la arquitectura del agente prohíben el apalancamiento y las ventas en corto. En activos de alta volatilidad como `BTC/USDT`, operar únicamente **en largo (`BUY` / `HOLD` / `SELL`) o permanecer en efectivo**:
1. Elimina el riesgo de liquidación por apalancamiento o pérdidas ilimitadas en rebotes violentos.
2. Mantiene coherencia exacta entre el backtest validado fuera de muestra y el comportamiento en simulación del agente.

### 3.2 Reglas Deterministas de Entrada, Mantenimiento, Salida e Invalidación
- **Entrada (`BUY`):** Solo si `btc_qty == 0` (en efectivo), el agente está `RUNNING`, y se cumplen simultáneamente:
  1. Pronóstico LSTM positivo sobre umbral: $\hat{y}_t > \delta = 0.0020$ (seleccionado en validación `VA` para superar la fricción de entrada/salida).
  2. Confirmación tendencial e impulso: `EMA 10 > EMA 20` y `RSI 14 < 72.0` (evita entrar en sobrecompra extrema).
- **Mantenimiento (`HOLD`):** Distingue explícitamente **mantener una posición abierta** (`btc_qty > 0` mientras no haya salida) de **permanecer en efectivo** (`btc_qty == 0` sin exposición).
- **Salidas e Invalidación (`SELL`):** Solo si `btc_qty > 0`, se cierra el `100%` de la posición existente cuando ocurre cualquiera de:
  1. **Stop Loss (`SL`):** `low <= stop_loss` o `close <= stop_loss` (`-2.0%` desde el precio de ejecución).
  2. **Take Profit (`TP`):** `high >= take_profit` o `close >= take_profit` (`+3.5%` desde el precio de ejecución).
  3. **Invalidación técnica:** Pronóstico negativo ($\hat{y}_t < 0$) acompañado de ruptura bajista (`EMA 10 < EMA 20`).

### 3.3 Límites de Riesgo y Análisis de Costos
Antes de ejecutar cualquier orden simulada se calculan y validan determinísticamente (el LLM **no** puede modificarlos):
- **Capital inicial Paper:** `$50,000.00 USDT`.
- **Tamaño máximo de posición:** `50%` del patrimonio total (`~$25,000 USDT` por operación; jamás excede el efectivo disponible).
- **Stop Loss / Take Profit obligatorios antes de operar:** `-2.0%` SL / `+3.5%` TP (relación beneficio/riesgo `1.75 : 1`).
- **Límite de pérdida diaria máxima:** `-3.0%` respecto al patrimonio de inicio del día (bloquea nuevas compras al alcanzarse).
- **Costos realistas en cada ejecución:** **`0.10%` de comisión + `0.02%` de deslizamiento (*slippage*)** tanto en compra como en venta.

---

## 📊 4. Evaluación del Modelo ML y Comparativa Fuera de Muestra (`TE`)

El modelo **`LSTM (v1.0-cap8-lstm)`** fue entrenado únicamente con `TR` (`1,384` días), seleccionado con `VA` (`296` días) y evaluado **fuera de muestra** sobre la partición intacta **`TE` (`2026-01-29` a `2026-11-22`, `n = 298` días)** bajo idéntico periodo y costos (**Comisión `0.10%` + Slippage `0.02%`**):

| Métrica de Error Predictivo (`TE`, `n=298`) | Valor Observado | Comparación |
| :--- | :---: | :--- |
| **Pronóstico Cero (Referencia simple)** | `RMSE = 0.023909` | Referencia base sin estructura |
| **Regresión Lineal (20 rezagos)** | `RMSE = 0.024144` | Empeora frente a cero por ruido lineal |
| **Modelo LSTM Congelado (`v1.0-cap8-lstm`)** | **`RMSE = 0.023883`** | **Supera a ambas referencias fuera de muestra** |

| Estrategia Simulada en `TE` (`298` días, Capital `$50,000`) | Patrimonio Final | Retorno Neto | Max Drawdown | Operaciones | Win Rate | Comisiones + Slippage |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Modelo LSTM + Controles de Riesgo (Sin LLM)** | **`$49,293.19`** | **`-1.41%`** | **`-2.04%`** | `4` (`2` cerradas) | `50.0%` | `$118.20` |
| **Buy & Hold (`BTCUSDT` pasivo con mismos costos)** | `$36,100.30` | `-27.80%` | `-31.94%` | `2` (`1` cerrada) | `0.0%` | `$103.31` |
| **Permanecer en Efectivo** | `$50,000.00` | `0.00%` | `0.00%` | `0` | `N/A` | `$0.00` |

### Demostración de Ciclos (Replay `TE` + Conexión en Vivo MEXC + Ollama)
- **Replay trazable en `TE` (`25` ciclos: `2026-10-04` a `2026-10-28`):** Ejecutó `1` operación completa (`BUY` el `2026-10-08` a `$81,772.37` y `SELL` el `2026-10-15` a `$82,217.23`), logrando patrimonio final de **`$50,085.78` (`+0.17%` neto, `-1.26%` max drawdown, `Win Rate: 100%`, `$60.11` en comisiones + slippage)**.
- **Ciclo `LIVE` en MEXC (`2026-12-01`):** Analizó la vela cerrada de `BTCUSDT` (`$59,607.11`), obtuvo pronóstico LSTM (`y_hat = 0.001121`) y consultó a `llama3.2` local en **`4,543.1 ms`**, devolviendo JSON válido (`HOLD`), mientras el motor determinista confirmó permanecer en efectivo sin exposición.
- **Limitaciones observadas:** En mercados bajistas prolongados como `TE` (`-27.80%` en `BTCUSDT`), la ventaja principal del modelo + reglas de riesgo proviene de filtrar entradas falsas y limitar el drawdown (`-2.04%` vs `-31.94%`), más que de generar retornos positivos altos en cada ventana. Asimismo, el LLM local (`llama3.2`) ocasionalmente redacta frases imprecisas en la explicación libre, por lo que el **motor determinista de riesgo** valida siempre su JSON y conserva la decisión final.

---

## 🧪 5. Pruebas Automatizadas de los 9 Escenarios de Error (`pytest`)

El archivo [`tests/test_agent_controls.py`](./tests/test_agent_controls.py) verifica automáticamente (`9/9 passed`):
1. **MEXC API sin respuesta / `HTTP 429`:** Reintentos limitados con espera exponencial y excepción controlada `MarketDataError`.
2. **Dato atrasado / vela aún abierta:** Descarte de vela no cerrada y rechazo si supera `max_data_age_seconds`.
3. **Ollama detenido:** Captura de error de conexión, registro en SQLite (`error_logs`) y fallback seguro a `HOLD`.
4. **JSON inválido / símbolo prohibido del LLM:** Rechazo estricto en `parse_and_validate_llm_json`.
5. **Clave de Gateway incorrecta + bloqueo de órdenes reales:** `HTTP 401` sin `X-API-Key` válida y `HTTP 403` en `POST /api/orders/real`.
6. **Saldo insuficiente y prohibición de venta en corto:** Rechazo determinista al intentar `SELL` con `btc_qty = 0` o `BUY` sin efectivo.
7. **Evento duplicado (idempotencia):** Ignora reprocesar la misma vela en SQLite sin duplicar órdenes.
8. **Reinicio del backend:** Recuperación exacta de `cash_usdt`, `btc_qty` y `last_candle_ts` desde `agent_paper.sqlite`.
9. **Botón de detención (`STOPPED`):** Bloquea nuevas compras conservando la posición abierta sin liquidación silenciosa.
10. **Ciclos Replay en `TE`:** Ejecución verificada de `25` ciclos válidos consecutivos.

---

## 🚀 6. Instalación y Ejecución (1 Solo Paso)

### Prerrequisitos
- **Python 3.11+**, **Node.js 18+** y **Ollama** corriendo localmente con `llama3.2` (`ollama pull llama3.2`).

### Opción Rápida (Windows — Backend + Frontend juntos)
1. Instala dependencias (solo la primera vez):
   ```bash
   pip install -r requirements.txt
   npm install
   ```
2. Ejecuta **`iniciar.bat`** (o `python run_app.py`).  
   - Si no existe `.env`, lo crea automáticamente desde `.env.example` con una `AGENT_API_KEY` aleatoria local (no se sube a Git) y te la imprime en consola.
   - Levanta el Backend en `http://127.0.0.1:8000` (docs en `/docs`) y la UI en `http://localhost:5173`.
3. Para correr las pruebas automatizadas de controles y errores:
   ```bash
   pytest -v
   ```
