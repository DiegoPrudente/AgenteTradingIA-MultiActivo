<script setup lang="ts">
import { computed, onMounted, ref } from 'vue';
import type {
  BenchmarkResponse,
  DashboardResponse,
  HealthResponse
} from './types/trading';
import {
  fetchBenchmark,
  fetchDashboard,
  fetchHealth,
  postAttemptRealOrder,
  postPauseAgent,
  postResetPaper,
  postRunCycle,
  postRunReplay,
  postStartAgent,
  postStopAgent
} from './services/agentApi';

const apiKeyInput = ref<string>('');
const selectedSymbol = ref<string>('NVDA');
const selectedInterval = ref<string>('1d');
const activeTab = ref<'decisions' | 'orders' | 'benchmark' | 'errors'>('decisions');

const health = ref<HealthResponse | null>(null);
const dashboard = ref<DashboardResponse | null>(null);
const benchmark = ref<BenchmarkResponse | null>(null);

const busy = ref<boolean>(false);
const bannerNotice = ref<string>('');
const errorNotice = ref<string>('');

const latestDecision = computed(() => dashboard.value?.decisions?.[0] ?? null);

const mainSignal = computed(() => {
  const lp = dashboard.value?.live_preview;
  if (!lp || lp.error) return 'HOLD';
  return lp.rule_signal || 'HOLD';
});

const statusBadgeClass = computed(() => {
  const s = dashboard.value?.state.status;
  if (s === 'RUNNING') return 'badge-green';
  if (s === 'PAUSED') return 'badge-gold';
  if (s === 'STOPPED') return 'badge-red';
  return 'badge-blue';
});

async function loadAll() {
  try {
    const [h, d, b] = await Promise.all([
      fetchHealth(),
      fetchDashboard(),
      fetchBenchmark()
    ]);
    health.value = h;
    dashboard.value = d;
    benchmark.value = b;
    selectedSymbol.value = d.state.symbol;
    selectedInterval.value = d.state.interval;
  } catch (err: unknown) {
    errorNotice.value = err instanceof Error ? err.message : String(err);
  }
}

async function runAction(fn: () => Promise<unknown>, okLabel?: string) {
  busy.value = true;
  errorNotice.value = '';
  bannerNotice.value = '';
  try {
    const res = (await fn()) as Record<string, unknown>;
    if (okLabel) {
      bannerNotice.value = String(res?.message || okLabel);
    }
    await loadAll();
  } catch (err: unknown) {
    errorNotice.value = err instanceof Error ? err.message : String(err);
  } finally {
    busy.value = false;
  }
}

async function handleRealOrderTest() {
  busy.value = true;
  errorNotice.value = '';
  bannerNotice.value = '';
  try {
    await postAttemptRealOrder();
  } catch (err: unknown) {
    errorNotice.value = `Prueba de seguridad exitosa (Bloqueo Real): ${
      err instanceof Error ? err.message : String(err)
    }`;
  } finally {
    await loadAll();
    busy.value = false;
  }
}

onMounted(() => {
  loadAll();
});
</script>

<template>
  <div class="app-wrapper">
    <!-- ENCABEZADO -->
    <header class="top-header">
      <div class="title-block">
        <h1>🤖 Agente de Trading IA — Simulador Paper + LSTM + Ollama Local</h1>
        <p>
          Arquitectura separada: Vue 3 (UI) → FastAPI Autenticado → LSTM Congelado + Ollama JSON → Motor de Riesgo → SQLite Paper
        </p>
      </div>
      <div class="badges" v-if="health && dashboard">
        <span class="badge badge-blue">Versión: v{{ dashboard.version }}</span>
        <span class="badge badge-green">🔒 SOLO SIMULACIÓN (Cero Órdenes Reales)</span>
        <span :class="['badge', health.ollama_connected ? 'badge-green' : 'badge-gold']">
          {{ health.ollama_connected ? `Ollama Conectado (${health.ollama_model})` : 'Ollama Offline (Respaldo Seguro)' }}
        </span>
        <span :class="['badge', statusBadgeClass]">Estado: {{ dashboard.state.status }}</span>
      </div>
    </header>

    <!-- BARRA DE CONTROL Y AUTENTICACIÓN -->
    <section class="toolbar-card">
      <div class="toolbar-row">
        <div class="field">
          <label>🔑 Clave Privada del Gateway (.env AGENT_API_KEY)</label>
          <input
            v-model="apiKeyInput"
            type="password"
            placeholder="Clave AGENT_API_KEY..."
          />
        </div>

        <div class="field">
          <label>Activo (Universo desde 2020-01-01)</label>
          <select v-model="selectedSymbol">
            <option value="NVDA">NVDA (NVIDIA)</option>
            <option value="TSLA">TSLA (Tesla)</option>
            <option value="COST">COST (Costco)</option>
            <option value="SPY">SPY (S&amp;P 500 ETF)</option>
            <option value="GLD">GLD (SPDR Gold Trust)</option>
            <option value="BTC-USD">BTC-USD (Bitcoin)</option>
          </select>
        </div>

        <div class="field">
          <label>Temporalidad de Vela Cerrada</label>
          <select v-model="selectedInterval">
            <option value="1d">1 día (1d - Entrenamiento LSTM)</option>
            <option value="1h">1 hora (1h)</option>
            <option value="15m">15 minutos (15m)</option>
            <option value="5m">5 minutos (5m)</option>
          </select>
        </div>

        <div class="field">
          <label>Dirección Permitida</label>
          <input type="text" value="SOLO LONG / Efectivo" readonly />
        </div>
      </div>

      <div class="btn-bar">
        <button
          class="btn btn-green"
          :disabled="busy"
          @click="runAction(() => postStartAgent(apiKeyInput, selectedSymbol, selectedInterval), 'Agente iniciado.')"
        >
          ▶ Iniciar Ciclo
        </button>
        <button
          class="btn btn-gold"
          :disabled="busy"
          @click="runAction(() => postPauseAgent(apiKeyInput), 'Agente pausado.')"
        >
          ⏸ Pausar
        </button>
        <button
          class="btn btn-red"
          :disabled="busy"
          @click="runAction(() => postStopAgent(apiKeyInput), 'Agente detenido.')"
        >
          ⏹ Detener
        </button>
        <button
          class="btn btn-blue"
          :disabled="busy"
          @click="runAction(() => postRunCycle(apiKeyInput, selectedSymbol, selectedInterval), 'Ciclo MEXC ejecutado.')"
        >
          ⚡ 1 Ciclo MEXC en Vivo
        </button>
        <button
          class="btn"
          :disabled="busy"
          @click="runAction(() => postRunReplay(apiKeyInput, 25, false), 'Replay de 25 ciclos en TE completado.')"
        >
          🔁 Replay TE (25 ciclos)
        </button>
        <button
          class="btn"
          :disabled="busy"
          @click="runAction(() => postResetPaper(apiKeyInput, selectedSymbol, selectedInterval), 'Cartera Paper reiniciada.')"
        >
          🔄 Reset Paper ($50k)
        </button>
        <button
          class="btn"
          style="border-color: #f85149; color: #ff7b72"
          :disabled="busy"
          @click="handleRealOrderTest"
        >
          🚫 Probar Bloqueo Orden Real
        </button>
      </div>
    </section>

    <div v-if="bannerNotice" class="notice notice-ok">✅ {{ bannerNotice }}</div>
    <div v-if="errorNotice" class="notice notice-err">⚠️ {{ errorNotice }}</div>

    <!-- SEÑAL ACTUAL: CUÁNDO ENTRAR, MANTENER O SALIR -->
    <section
      v-if="dashboard && dashboard.live_preview && !dashboard.live_preview.error"
      :class="['action-banner', `banner-${mainSignal}`]"
    >
      <div class="banner-top">
        <div class="banner-title">
          <span v-if="mainSignal === 'BUY'" style="color: #3fb950">
            🟢 ENTRAR EN LONG (COMPRAR) — {{ dashboard.live_preview.symbol }}
          </span>
          <span v-else-if="mainSignal === 'SELL'" style="color: #ff7b72">
            🔴 CERRAR POSICIÓN (VENDER) — {{ dashboard.live_preview.symbol }}
          </span>
          <span v-else-if="dashboard.state.btc_qty > 0" style="color: #58a6ff">
            🔵 MANTENER POSICIÓN ABIERTA — {{ dashboard.live_preview.symbol }}
          </span>
          <span v-else style="color: #e3b341">
            🟡 PERMANECER EN EFECTIVO (ESPERAR) — {{ dashboard.live_preview.symbol }}
          </span>
        </div>
        <span style="font-size: 0.8rem; color: #9ba7b8">
          Vela cerrada: <strong>{{ dashboard.live_preview.candle_close_time }}</strong>
        </span>
      </div>

      <p style="font-size: 0.9rem; color: #c9d1d9">
        <strong>Regla activa ({{ dashboard.live_preview.rule_reason }}):</strong>
        Pronóstico LSTM <code>y_hat = {{ dashboard.live_preview.y_hat }}</code> (umbral δ = {{ dashboard.risk_settings.signal_threshold_delta }}) |
        EMA10 = ${{ dashboard.live_preview.ema10 }} vs EMA20 = ${{ dashboard.live_preview.ema20 }} |
        RSI14 = {{ dashboard.live_preview.rsi14 }} | MACD Hist = {{ dashboard.live_preview.macd_hist }}.
      </p>

      <div class="kpi-grid">
        <div class="kpi-box">
          <div class="kpi-label">Cierre Vela MEXC</div>
          <div class="kpi-val">${{ dashboard.live_preview.close?.toLocaleString('en-US') }}</div>
          <div class="kpi-sub">Solo velas cerradas (cero look-ahead)</div>
        </div>
        <div class="kpi-box">
          <div class="kpi-label">Tamaño de Orden Permitido</div>
          <div class="kpi-val">
            ${{ (dashboard.metrics.equity_usdt * dashboard.risk_settings.max_position_pct).toLocaleString('en-US', { maximumFractionDigits: 2 }) }}
          </div>
          <div class="kpi-sub">Máx. {{ (dashboard.risk_settings.max_position_pct * 100).toFixed(0) }}% del patrimonio (sin apalancamiento)</div>
        </div>
        <div class="kpi-box">
          <div class="kpi-label" style="color: #3fb950">Take Profit (TP +{{ (dashboard.risk_settings.take_profit_pct * 100).toFixed(1) }}%)</div>
          <div class="kpi-val" style="color: #3fb950">
            ${{ (dashboard.state.take_profit ?? dashboard.live_preview.suggested_tp)?.toLocaleString('en-US') }}
          </div>
          <div class="kpi-sub">Cierre automático al alcanzar meta</div>
        </div>
        <div class="kpi-box">
          <div class="kpi-label" style="color: #ff7b72">Stop Loss (SL -{{ (dashboard.risk_settings.stop_loss_pct * 100).toFixed(1) }}%)</div>
          <div class="kpi-val" style="color: #ff7b72">
            ${{ (dashboard.state.stop_loss ?? dashboard.live_preview.suggested_sl)?.toLocaleString('en-US') }}
          </div>
          <div class="kpi-sub">Invalidación técnica y corte de pérdida</div>
        </div>
      </div>
    </section>

    <!-- DOS COLUMNAS: CARTERA PAPER + RIESGO | MODELO LSTM + OLLAMA JSON -->
    <div v-if="dashboard" class="two-col">
      <!-- Cartera Paper y Controles de Riesgo -->
      <div class="panel-card">
        <h2>
          <span>💼 Simulador Paper Trading &amp; Control de Riesgo</span>
          <span class="badge badge-blue">SQLite Persistente</span>
        </h2>

        <div class="mini-stats">
          <div class="mini-stat">
            <span>Patrimonio Total</span>
            <strong>${{ dashboard.metrics.equity_usdt.toLocaleString('en-US') }}</strong>
          </div>
          <div class="mini-stat">
            <span>Efectivo Disponible</span>
            <strong>${{ dashboard.state.cash_usdt.toLocaleString('en-US', { maximumFractionDigits: 2 }) }}</strong>
          </div>
          <div class="mini-stat">
            <span>Posición ({{ dashboard.state.symbol }})</span>
            <strong>{{ dashboard.state.btc_qty.toFixed(6) }}</strong>
          </div>
          <div class="mini-stat">
            <span>Rentabilidad Neta</span>
            <strong :style="{ color: dashboard.metrics.net_return_pct >= 0 ? '#3fb950' : '#ff7b72' }">
              {{ dashboard.metrics.net_return_pct >= 0 ? '+' : '' }}{{ dashboard.metrics.net_return_pct }}%
            </strong>
          </div>
          <div class="mini-stat">
            <span>Max Drawdown</span>
            <strong style="color: #ff7b72">{{ dashboard.metrics.max_drawdown_pct }}%</strong>
          </div>
          <div class="mini-stat">
            <span>Comisiones + Slippage</span>
            <strong>${{ (dashboard.metrics.total_fees_usdt + dashboard.metrics.total_slippage_usdt).toFixed(2) }}</strong>
          </div>
        </div>

        <p style="font-size: 0.8rem; color: #9ba7b8; line-height: 1.45">
          <strong>Límites deterministas (inmodificables por el LLM):</strong>
          Exposición máx. <code>{{ dashboard.risk_settings.max_position_pct * 100 }}%</code> |
          Pérdida diaria máx. <code>-{{ dashboard.risk_settings.max_daily_loss_pct * 100 }}%</code> |
          Comisión <code>{{ (dashboard.risk_settings.commission_rate * 100).toFixed(2) }}%</code> +
          Deslizamiento <code>{{ (dashboard.risk_settings.slippage_rate * 100).toFixed(2) }}%</code> |
          Operaciones cerradas: <code>{{ dashboard.metrics.closed_trades }}</code>
          <span v-if="dashboard.metrics.win_rate_pct !== null"> (Win Rate: <code>{{ dashboard.metrics.win_rate_pct }}%</code>)</span>.
        </p>
      </div>

      <!-- Última Decisión del LLM Local (JSON Estructurado + Validación de Riesgo) -->
      <div class="panel-card">
        <h2>
          <span>🧠 Última Decisión: LSTM + Ollama JSON + Riesgo</span>
          <span v-if="latestDecision" :class="['badge', latestDecision.risk_approved ? 'badge-green' : 'badge-red']">
            {{ latestDecision.final_action }} ({{ latestDecision.mode }})
          </span>
        </h2>

        <div v-if="latestDecision">
          <div class="json-box">{{ latestDecision.llm_parsed_json || latestDecision.llm_reason }}</div>
          <p style="font-size: 0.8rem; color: #9ba7b8; line-height: 1.4">
            <strong>Dictamen Riesgo:</strong> {{ latestDecision.risk_reason }}<br />
            <strong>Modelo ML:</strong> <code>{{ latestDecision.model_version }}</code> (<code>y_hat={{ latestDecision.y_hat }}</code>) |
            <strong>Latencia LLM:</strong> <code>{{ latestDecision.llm_latency_ms }} ms</code>
          </p>
        </div>
        <p v-else style="font-size: 0.86rem; color: #8b949e">
          Aún no hay decisiones registradas. Ingresa tu clave del Gateway arriba y pulsa
          <strong>"⚡ 1 Ciclo MEXC en Vivo"</strong> o <strong>"🔁 Replay TE (25 ciclos)"</strong>.
        </p>
      </div>
    </div>

    <!-- PESTAÑAS INFERIORES: AUDITORÍA, BENCHMARK TE Y LOG DE ERRORES -->
    <section v-if="dashboard" class="panel-card">
      <div class="tabs">
        <button :class="['tab-btn', { active: activeTab === 'decisions' }]" @click="activeTab = 'decisions'">
          📋 Decisiones Reconstruibles ({{ dashboard.decisions.length }})
        </button>
        <button :class="['tab-btn', { active: activeTab === 'orders' }]" @click="activeTab = 'orders'">
          🧾 Órdenes Paper ({{ dashboard.orders.length }})
        </button>
        <button :class="['tab-btn', { active: activeTab === 'benchmark' }]" @click="activeTab = 'benchmark'">
          📊 Comparativa Fuera de Muestra (TE)
        </button>
        <button :class="['tab-btn', { active: activeTab === 'errors' }]" @click="activeTab = 'errors'">
          🛡️ Registro de Errores y Rechazos ({{ dashboard.errors.length }})
        </button>
      </div>

      <!-- TAB 1: DECISIONES -->
      <div v-if="activeTab === 'decisions'" class="table-wrap">
        <table>
          <thead>
            <tr>
              <th>ID</th>
              <th>Modo</th>
              <th>Vela Cerrada</th>
              <th>Cierre</th>
              <th>LSTM y_hat</th>
              <th>Regla</th>
              <th>Propuesta LLM</th>
              <th>Riesgo / Motivo</th>
              <th>Acción Final</th>
              <th>Patrimonio</th>
            </tr>
          </thead>
          <tbody>
            <tr v-for="d in dashboard.decisions" :key="d.id">
              <td>#{{ d.id }}</td>
              <td>{{ d.mode }}</td>
              <td>{{ d.candle_close_time }}</td>
              <td>${{ d.close_price }}</td>
              <td>{{ d.y_hat }}</td>
              <td>{{ d.rule_signal }}</td>
              <td>{{ d.llm_action }}</td>
              <td>{{ d.risk_reason }}</td>
              <td style="font-weight: 800">{{ d.final_action }}</td>
              <td>${{ d.equity_after.toLocaleString('en-US') }}</td>
            </tr>
          </tbody>
        </table>
      </div>

      <!-- TAB 2: ÓRDENES PAPER -->
      <div v-if="activeTab === 'orders'" class="table-wrap">
        <table>
          <thead>
            <tr>
              <th>Orden</th>
              <th>Modo</th>
              <th>Vela</th>
              <th>Lado</th>
              <th>Cantidad BTC</th>
              <th>Precio Ejec.</th>
              <th>Comisión + Slippage</th>
              <th>TP / SL</th>
              <th>Motivo</th>
              <th>PnL Realizado</th>
            </tr>
          </thead>
          <tbody>
            <tr v-if="dashboard.orders.length === 0">
              <td colspan="10" style="text-align: center; color: #8b949e; padding: 1rem">
                Sin órdenes Paper ejecutadas todavía (pulsa "Replay TE (25 ciclos)" o espera señal de entrada).
              </td>
            </tr>
            <tr v-for="o in dashboard.orders" :key="o.id">
              <td>#{{ o.id }}</td>
              <td>{{ o.mode }}</td>
              <td>{{ o.candle_close_time }}</td>
              <td :style="{ color: o.side === 'BUY' ? '#3fb950' : '#ff7b72', fontWeight: 800 }">{{ o.side }}</td>
              <td>{{ o.qty_btc }}</td>
              <td>${{ o.exec_price }}</td>
              <td>${{ (o.commission_usdt + o.slippage_usdt).toFixed(2) }}</td>
              <td>{{ o.take_profit ?? '-' }} / {{ o.stop_loss ?? '-' }}</td>
              <td>{{ o.close_reason }}</td>
              <td>{{ o.realized_pnl_usdt !== null ? `$${o.realized_pnl_usdt}` : '-' }}</td>
            </tr>
          </tbody>
        </table>
      </div>

      <!-- TAB 3: BENCHMARK FUERA DE MUESTRA TE -->
      <div v-if="activeTab === 'benchmark' && benchmark" class="table-wrap">
        <p style="font-size: 0.82rem; color: #9ba7b8; margin-bottom: 0.65rem">
          <strong>Evaluación fuera de muestra (TE: {{ benchmark.te_period }}, n = {{ benchmark.te_samples }} días):</strong>
          RMSE LSTM = <code>{{ benchmark.rmse_lstm }}</code> vs Pronóstico Cero = <code>{{ benchmark.rmse_zero_baseline }}</code> vs Regresión Lineal = <code>{{ benchmark.rmse_linear_baseline }}</code>
          ({{ benchmark.costs_applied }}).
        </p>
        <table>
          <thead>
            <tr>
              <th>Estrategia (Mismo Periodo TE y Costos)</th>
              <th>Patrimonio Final</th>
              <th>Retorno Neto</th>
              <th>Max Drawdown</th>
              <th>Operaciones</th>
              <th>Win Rate</th>
              <th>Comisiones</th>
              <th>Slippage</th>
            </tr>
          </thead>
          <tbody>
            <tr v-for="s in benchmark.strategies" :key="s.name">
              <td style="font-weight: 700">{{ s.name }}</td>
              <td>${{ s.final_equity_usdt.toLocaleString('en-US') }}</td>
              <td :style="{ color: s.net_return_pct >= 0 ? '#3fb950' : '#ff7b72', fontWeight: 700 }">
                {{ s.net_return_pct >= 0 ? '+' : '' }}{{ s.net_return_pct }}%
              </td>
              <td style="color: #ff7b72">{{ s.max_drawdown_pct }}%</td>
              <td>{{ s.operations }}</td>
              <td>{{ s.win_rate_pct !== null ? `${s.win_rate_pct}%` : 'N/A' }}</td>
              <td>${{ s.total_fees_usdt }}</td>
              <td>${{ s.total_slippage_usdt }}</td>
            </tr>
          </tbody>
        </table>
      </div>

      <!-- TAB 4: LOG DE ERRORES -->
      <div v-if="activeTab === 'errors'" class="table-wrap">
        <table>
          <thead>
            <tr>
              <th>Hora (UTC)</th>
              <th>Escenario</th>
              <th>Severidad</th>
              <th>Detalle del Control / Rechazo</th>
            </tr>
          </thead>
          <tbody>
            <tr v-for="e in dashboard.errors" :key="e.id">
              <td>{{ e.created_utc.slice(0, 19) }}Z</td>
              <td><code>{{ e.scenario }}</code></td>
              <td>{{ e.severity }}</td>
              <td>{{ e.message }}</td>
            </tr>
          </tbody>
        </table>
      </div>
    </section>
  </div>
</template>