export interface AgentState {
  status: 'IDLE' | 'RUNNING' | 'PAUSED' | 'STOPPED';
  symbol: string;
  interval: string;
  initial_capital: number;
  cash_usdt: number;
  btc_qty: number;
  entry_price: number | null;
  stop_loss: number | null;
  take_profit: number | null;
  last_candle_ts: string | null;
  total_cycles: number;
  total_fees_usdt: number;
  total_slippage_usdt: number;
  updated_utc: string;
}

export interface PortfolioMetrics {
  equity_usdt: number;
  net_return_pct: number;
  max_drawdown_pct: number;
  closed_trades: number;
  win_rate_pct: number | null;
  total_fees_usdt: number;
  total_slippage_usdt: number;
}

export interface RiskSettings {
  initial_capital_usdt: number;
  max_position_pct: number;
  stop_loss_pct: number;
  take_profit_pct: number;
  max_daily_loss_pct: number;
  commission_rate: number;
  slippage_rate: number;
  signal_threshold_delta: number;
  max_data_age_seconds: number;
  allow_short_selling: boolean;
  allow_leverage: boolean;
  strategy_direction: string;
}

export interface LivePreview {
  symbol?: string;
  interval?: string;
  candle_close_time?: string;
  close?: number;
  y_hat?: number;
  ema10?: number;
  ema20?: number;
  rsi14?: number;
  macd_hist?: number;
  rule_signal?: 'BUY' | 'HOLD' | 'SELL';
  rule_reason?: string;
  suggested_tp?: number | null;
  suggested_sl?: number | null;
  error?: string;
}

export interface DecisionRecord {
  id: number;
  created_utc: string;
  mode: 'LIVE' | 'REPLAY';
  symbol: string;
  interval: string;
  candle_close_time: string;
  close_price: number;
  y_hat: number;
  model_version: string;
  ema10: number;
  ema20: number;
  rsi14: number;
  macd_hist: number;
  rule_signal: string;
  llm_prompt: string;
  llm_raw_response: string;
  llm_parsed_json: string | null;
  llm_action: string;
  llm_reason: string;
  llm_latency_ms: number;
  risk_approved: number;
  risk_reason: string;
  final_action: 'BUY' | 'HOLD' | 'SELL' | 'REJECTED';
  equity_before: number;
  equity_after: number;
}

export interface OrderRecord {
  id: number;
  decision_id: number;
  created_utc: string;
  mode: 'LIVE' | 'REPLAY';
  symbol: string;
  interval: string;
  candle_close_time: string;
  side: 'BUY' | 'SELL';
  qty_btc: number;
  exec_price: number;
  gross_usdt: number;
  commission_usdt: number;
  slippage_usdt: number;
  stop_loss: number | null;
  take_profit: number | null;
  close_reason: string;
  realized_pnl_usdt: number | null;
}

export interface ErrorRecord {
  id: number;
  created_utc: string;
  scenario: string;
  severity: string;
  message: string;
  recovered: number;
}

export interface DashboardResponse {
  version: string;
  simulation_only: boolean;
  state: AgentState;
  metrics: PortfolioMetrics;
  risk_settings: RiskSettings;
  live_preview: LivePreview | null;
  decisions: DecisionRecord[];
  orders: OrderRecord[];
  errors: ErrorRecord[];
}

export interface HealthResponse {
  status: string;
  version: string;
  simulation_only: boolean;
  real_trading_blocked: boolean;
  model_version: string;
  ollama_model: string;
  ollama_connected: boolean;
  supported_symbols: string[];
}

export interface BenchmarkStrategy {
  name: string;
  final_equity_usdt: number;
  net_return_pct: number;
  max_drawdown_pct: number;
  operations: number;
  closed_trades: number;
  win_rate_pct: number | null;
  total_fees_usdt: number;
  total_slippage_usdt: number;
}

export interface BenchmarkResponse {
  te_period: string;
  te_samples: number;
  model_version: string;
  rmse_zero_baseline: number;
  rmse_linear_baseline: number;
  rmse_lstm: number;
  costs_applied: string;
  strategies: BenchmarkStrategy[];
}
