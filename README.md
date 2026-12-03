# Agente de Trading IA Multi-Activo — Simulador Paper + LSTM + Ollama Local (v0.3.0)

Autor: Diego Flores Prudente (DiegoPrudente/AgenteTradingIA-MultiActivo)
Institución: Universidad Iberoamericana León — Ingeniería en Inteligencia Artificial / Ciencia de Datos aplicada a la Economía
Universo de activos (desde 2020-01-01): NVDA, TSLA, COST, SPY, GLD, BTC-USD
Versión actual: v0.3.0
Estado: 100% Simulación (Paper Trading) — Órdenes reales explícitamente bloqueadas (HTTP 403)

---

## 1. Pantallas de la Aplicación Funcionando

### Panel Principal: Señal de Entrada/Salida, Cartera Paper y Dictamen JSON de Ollama Local
![Dashboard Principal del Agente de Trading IA](./docs/captura_dashboard_principal.png)

### Ejecución de Simulador Paper: Órdenes, Comisiones, Slippage y PnL
![Órdenes Paper y Auditoría](./docs/captura_ordenes_paper.png)

---

## 2. Arquitectura Separada y Tecnologías en Uso

El sistema separa la interfaz gráfica, el servidor autenticado, el modelo predictivo, el LLM local, el motor de riesgo y la persistencia en simulación:

- Interfaz Gráfica (UI): Vue 3, Vite y TypeScript en src/App.vue y src/services/agentApi.ts. Permite seleccionar entre NVDA, TSLA, COST, SPY, GLD y BTC-USD, controlar el agente (Iniciar, Pausar, Detener), revisar el estado Paper y consultar las tablas reconstruibles. No almacena secretos ni expone variables sensibles en el frontend.
- Servidor / Gateway: Python 3.15, FastAPI, Uvicorn y Pydantic en backend/main.py y backend/config.py. Protege el control del agente y el acceso al gateway con AGENT_API_KEY cargada desde .env local (excluido de Git) y rechaza cualquier intento de orden real con HTTP 403.
- Modelo Predictivo ML: PyTorch (LSTM), scikit-learn y joblib con los artefactos models/mejor_lstm_cfg1_h32_lr1e-3_seed42.pt y models/scaler_TR_cap8.joblib. Genera la predicción a un periodo (y_hat) a partir de los últimos 20 rezagos de velas cerradas usando partición temporal (TR / VA / TE) y escalamiento ajustado únicamente en TR para evitar fuga de datos futuros.
- IA Asesora Local: Ollama corriendo en local con el modelo llama3.2 en http://localhost:11434/api/generate, integrado en backend/llm_gateway.py. Exige salida en JSON estricto (accion, simbolo, fecha_vela, justificacion), restringe los símbolos a la lista permitida (NVDA, TSLA, COST, SPY, GLD, BTC-USD) y aplica fallback seguro a HOLD ante fallos de conexión, tiempos de espera o JSON inválido.
- Datos Históricos y Simulación Paper: yfinance, Pandas y NumPy en backend/market_data.py, junto con backend/risk_and_paper.py. Obtiene series históricas desde 2020-01-01 descartando velas abiertas o incompletas y ejecuta todas las operaciones únicamente en cartera simulada.
- Persistencia y Pruebas: SQLite en backend/database.py (tablas agent_state, candles, decisions, orders_paper y error_logs) con idempotencia por vela y recuperación tras reinicio, respaldado por pruebas automatizadas con pytest en tests/test_agent_controls.py.

---

## 3. Estrategia Financiera, Reglas de Operación y Control de Riesgo

### Justificación de operar SOLO LONG / Efectivo
El agente opera únicamente en largo (BUY / HOLD / SELL) o permaneciendo en efectivo, sin apalancamiento ni ventas en corto:
- Evita liquidaciones forzadas por apalancamiento o pérdidas ilimitadas en rebotes bruscos.
- Mantiene coherencia entre la evaluación fuera de muestra (TE) y el comportamiento en simulación Paper.

### Reglas Deterministas de Entrada, Mantenimiento, Salida e Invalidación
- Entrada (BUY): Solo con posición en efectivo (cantidad igual a cero en el activo), agente en estado RUNNING y cumplimiento simultáneo de y_hat > delta (0.0020), EMA 10 > EMA 20 y RSI 14 < 72.0.
- Mantenimiento (HOLD): Distingue entre mantener una posición abierta y permanecer en efectivo sin exposición cuando no se cumplen condiciones de entrada o salida.
- Salidas e Invalidación (SELL): Con posición abierta, liquida el 100% de la posición ante Stop Loss (-2.0% desde el precio de ejecución), Take Profit (+3.5% desde el precio de ejecución) o invalidación técnica cuando y_hat < 0 junto con ruptura bajista EMA 10 < EMA 20.

### Límites de Riesgo y Análisis de Costos
Antes de ejecutar cualquier orden simulada se aplican controles deterministas inmodificables por el LLM:
- Capital inicial Paper: $50,000.00 en simulación.
- Tamaño máximo de posición: 50% del patrimonio total (sin exceder el efectivo disponible).
- Stop Loss y Take Profit obligatorios antes de operar: -2.0% SL y +3.5% TP.
- Límite de pérdida diaria máxima: -3.0% respecto al patrimonio inicial del día.
- Costos de ejecución: 0.10% de comisión y 0.02% de deslizamiento (slippage) en cada operación, evaluando rentabilidad neta, max drawdown y consistencia.

---

## 4. Historial de Commits, Versiones y Tecnologías

- v0.1.0 (Push inicial): Creación del repositorio público DiegoPrudente/AgenteTradingIA-MultiActivo, configuración del entorno virtual en macOS, autenticación por AGENT_API_KEY y bloqueo explícito de órdenes reales (HTTP 403). Tecnologías en uso: Python, FastAPI, Uvicorn, Vue 3, TypeScript y SQLite.
- v0.2.0 (Universo multi-activo desde 2020-01-01): Configuración de NVDA, TSLA, COST, SPY, GLD y BTC-USD desde 2020-01-01 en backend/config.py, backend/market_data.py y backend/main.py, incorporando yfinance en requirements.txt. Tecnologías en uso: Python, yfinance, Pandas, NumPy, PyTorch (LSTM) y scikit-learn.
- v0.3.0 (Validación IA, UI, pruebas y capturas en README): Restricción del JSON de Ollama (llama3.2) a los 6 activos en backend/llm_gateway.py, actualización del selector en src/App.vue, validación con pytest y documentación de capturas en docs/. Tecnologías en uso: Ollama (llama3.2), pytest, FastAPI, Vue 3, Vite y TypeScript.

