import type { BenchmarkResponse, DashboardResponse, HealthResponse } from '../types/trading';

async function requestJson<T>(url: string, options: RequestInit = {}): Promise<T> {
  const res = await fetch(url, options);
  const body = await res.json().catch(() => ({}));
  if (!res.ok) {
    const detail = body?.detail || `Error HTTP ${res.status}`;
    throw new Error(detail);
  }
  return body as T;
}

export function fetchHealth(): Promise<HealthResponse> {
  return requestJson<HealthResponse>('/api/health');
}

export function fetchDashboard(mode?: string): Promise<DashboardResponse> {
  const qs = mode ? `?mode=${encodeURIComponent(mode)}` : '';
  return requestJson<DashboardResponse>(`/api/dashboard${qs}`);
}

export function fetchBenchmark(): Promise<BenchmarkResponse> {
  return requestJson<BenchmarkResponse>('/api/benchmark');
}

function authHeaders(apiKey: string): HeadersInit {
  return {
    'Content-Type': 'application/json',
    'X-API-Key': apiKey
  };
}

export function postStartAgent(apiKey: string, symbol: string, interval: string) {
  return requestJson<{ message: string }>('/api/agent/start', {
    method: 'POST',
    headers: authHeaders(apiKey),
    body: JSON.stringify({ symbol, interval })
  });
}

export function postPauseAgent(apiKey: string) {
  return requestJson<{ message: string }>('/api/agent/pause', {
    method: 'POST',
    headers: authHeaders(apiKey)
  });
}

export function postStopAgent(apiKey: string) {
  return requestJson<{ message: string }>('/api/agent/stop', {
    method: 'POST',
    headers: authHeaders(apiKey)
  });
}

export function postRunCycle(apiKey: string, symbol: string, interval: string) {
  return requestJson<{ skipped_duplicate?: boolean; message?: string; final_action?: string }>('/api/agent/cycle', {
    method: 'POST',
    headers: authHeaders(apiKey),
    body: JSON.stringify({ symbol, interval })
  });
}

export function postRunReplay(apiKey: string, cycles = 25, useLlm = false) {
  return requestJson<{ cycles_executed: number; te_window: string }>('/api/agent/replay', {
    method: 'POST',
    headers: authHeaders(apiKey),
    body: JSON.stringify({ cycles, use_llm: useLlm, start_offset: 248 })
  });
}

export function postResetPaper(apiKey: string, symbol: string, interval: string) {
  return requestJson<{ message: string }>('/api/agent/reset-paper', {
    method: 'POST',
    headers: authHeaders(apiKey),
    body: JSON.stringify({ symbol, interval })
  });
}

export function postAttemptRealOrder() {
  return requestJson<unknown>('/api/orders/real', { method: 'POST' });
}
