import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional


SCHEMA_SQL = """
PRAGMA foreign_keys = ON;
PRAGMA journal_mode = WAL;

CREATE TABLE IF NOT EXISTS agent_state (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    status TEXT NOT NULL DEFAULT 'IDLE' CHECK (status IN ('IDLE', 'RUNNING', 'PAUSED', 'STOPPED')),
    symbol TEXT NOT NULL,
    interval TEXT NOT NULL,
    initial_capital REAL NOT NULL,
    cash_usdt REAL NOT NULL CHECK (cash_usdt >= 0),
    btc_qty REAL NOT NULL CHECK (btc_qty >= 0),
    entry_price REAL,
    stop_loss REAL,
    take_profit REAL,
    day_ref TEXT,
    day_start_equity REAL NOT NULL,
    last_candle_ts TEXT,
    total_cycles INTEGER NOT NULL DEFAULT 0,
    total_fees_usdt REAL NOT NULL DEFAULT 0.0,
    total_slippage_usdt REAL NOT NULL DEFAULT 0.0,
    updated_utc TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS candles (
    symbol TEXT NOT NULL,
    interval TEXT NOT NULL,
    close_time_utc TEXT NOT NULL,
    open REAL NOT NULL,
    high REAL NOT NULL,
    low REAL NOT NULL,
    close REAL NOT NULL,
    volume REAL NOT NULL CHECK (volume >= 0),
    source TEXT NOT NULL,
    PRIMARY KEY (symbol, interval, close_time_utc)
);

CREATE TABLE IF NOT EXISTS decisions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_utc TEXT NOT NULL,
    mode TEXT NOT NULL CHECK (mode IN ('LIVE', 'REPLAY')),
    symbol TEXT NOT NULL,
    interval TEXT NOT NULL,
    candle_close_time TEXT NOT NULL,
    close_price REAL NOT NULL,
    y_hat REAL NOT NULL,
    model_version TEXT NOT NULL,
    ema10 REAL NOT NULL,
    ema20 REAL NOT NULL,
    rsi14 REAL NOT NULL,
    macd_hist REAL NOT NULL,
    rule_signal TEXT NOT NULL,
    llm_prompt TEXT NOT NULL,
    llm_raw_response TEXT NOT NULL,
    llm_parsed_json TEXT,
    llm_action TEXT NOT NULL,
    llm_reason TEXT NOT NULL,
    llm_latency_ms REAL NOT NULL,
    risk_approved INTEGER NOT NULL CHECK (risk_approved IN (0, 1)),
    risk_reason TEXT NOT NULL,
    final_action TEXT NOT NULL CHECK (final_action IN ('BUY', 'HOLD', 'SELL', 'REJECTED')),
    equity_before REAL NOT NULL,
    equity_after REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS orders_paper (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    decision_id INTEGER NOT NULL,
    created_utc TEXT NOT NULL,
    mode TEXT NOT NULL CHECK (mode IN ('LIVE', 'REPLAY')),
    symbol TEXT NOT NULL,
    interval TEXT NOT NULL,
    candle_close_time TEXT NOT NULL,
    side TEXT NOT NULL CHECK (side IN ('BUY', 'SELL')),
    qty_btc REAL NOT NULL CHECK (qty_btc > 0),
    exec_price REAL NOT NULL CHECK (exec_price > 0),
    gross_usdt REAL NOT NULL CHECK (gross_usdt > 0),
    commission_usdt REAL NOT NULL CHECK (commission_usdt >= 0),
    slippage_usdt REAL NOT NULL CHECK (slippage_usdt >= 0),
    stop_loss REAL,
    take_profit REAL,
    close_reason TEXT NOT NULL,
    realized_pnl_usdt REAL,
    FOREIGN KEY (decision_id) REFERENCES decisions(id),
    UNIQUE (mode, symbol, interval, candle_close_time, side)
);

CREATE TABLE IF NOT EXISTS error_logs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_utc TEXT NOT NULL,
    scenario TEXT NOT NULL,
    severity TEXT NOT NULL,
    message TEXT NOT NULL,
    recovered INTEGER NOT NULL DEFAULT 1
);
"""


class TradingDatabase:
    def __init__(self, db_path: Path, initial_capital: float, default_symbol: str, default_interval: str):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.initial_capital = float(initial_capital)
        self.default_symbol = default_symbol
        self.default_interval = default_interval
        self._init_db()

    @contextmanager
    def connect(self):
        conn = sqlite3.connect(str(self.db_path), timeout=30)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_db(self):
        now_utc = datetime.now(timezone.utc).isoformat()
        day_ref = now_utc[:10]
        with self.connect() as conn:
            conn.executescript(SCHEMA_SQL)
            row = conn.execute("SELECT id FROM agent_state WHERE id = 1").fetchone()
            if row is None:
                conn.execute(
                    """
                    INSERT INTO agent_state (
                        id, status, symbol, interval, initial_capital, cash_usdt, btc_qty,
                        entry_price, stop_loss, take_profit, day_ref, day_start_equity,
                        last_candle_ts, total_cycles, total_fees_usdt, total_slippage_usdt, updated_utc
                    ) VALUES (1, 'IDLE', ?, ?, ?, ?, 0.0, NULL, NULL, NULL, ?, ?, NULL, 0, 0.0, 0.0, ?)
                    """,
                    (
                        self.default_symbol,
                        self.default_interval,
                        self.initial_capital,
                        self.initial_capital,
                        day_ref,
                        self.initial_capital,
                        now_utc,
                    ),
                )

    def reset_paper(self, initial_capital: Optional[float] = None, symbol: Optional[str] = None, interval: Optional[str] = None, clear_history: bool = True):
        cap = float(initial_capital if initial_capital is not None else self.initial_capital)
        now_utc = datetime.now(timezone.utc).isoformat()
        with self.connect() as conn:
            st = dict(conn.execute("SELECT * FROM agent_state WHERE id = 1").fetchone())
            sym = symbol or st["symbol"]
            itv = interval or st["interval"]
            if clear_history:
                conn.execute("DELETE FROM orders_paper")
                conn.execute("DELETE FROM decisions")
            conn.execute(
                """
                UPDATE agent_state
                SET status = 'IDLE',
                    symbol = ?,
                    interval = ?,
                    initial_capital = ?,
                    cash_usdt = ?,
                    btc_qty = 0.0,
                    entry_price = NULL,
                    stop_loss = NULL,
                    take_profit = NULL,
                    day_ref = ?,
                    day_start_equity = ?,
                    last_candle_ts = NULL,
                    total_cycles = 0,
                    total_fees_usdt = 0.0,
                    total_slippage_usdt = 0.0,
                    updated_utc = ?
                WHERE id = 1
                """,
                (sym, itv, cap, cap, now_utc[:10], cap, now_utc),
            )
        return self.get_state()

    def get_state(self) -> Dict[str, Any]:
        with self.connect() as conn:
            row = conn.execute("SELECT * FROM agent_state WHERE id = 1").fetchone()
            return dict(row)

    def update_state(self, **fields) -> Dict[str, Any]:
        if not fields:
            return self.get_state()
        fields["updated_utc"] = datetime.now(timezone.utc).isoformat()
        cols = ", ".join(f"{k} = ?" for k in fields.keys())
        vals = list(fields.values())
        with self.connect() as conn:
            conn.execute(f"UPDATE agent_state SET {cols} WHERE id = 1", vals)
        return self.get_state()

    def save_candle(self, symbol: str, interval: str, close_time_utc: str, open_p: float, high_p: float, low_p: float, close_p: float, volume: float, source: str):
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO candles (symbol, interval, close_time_utc, open, high, low, close, volume, source)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(symbol, interval, close_time_utc) DO UPDATE SET
                    open=excluded.open, high=excluded.high, low=excluded.low,
                    close=excluded.close, volume=excluded.volume, source=excluded.source
                """,
                (symbol, interval, close_time_utc, open_p, high_p, low_p, close_p, volume, source),
            )

    def is_candle_already_processed(self, mode: str, symbol: str, interval: str, candle_close_time: str) -> bool:
        with self.connect() as conn:
            row = conn.execute(
                """
                SELECT id FROM decisions
                WHERE mode = ? AND symbol = ? AND interval = ? AND candle_close_time = ?
                  AND final_action IN ('BUY', 'SELL', 'HOLD')
                LIMIT 1
                """,
                (mode, symbol, interval, candle_close_time),
            ).fetchone()
            return row is not None

    def insert_decision(self, payload: Dict[str, Any]) -> int:
        cols = list(payload.keys())
        placeholders = ", ".join(["?"] * len(cols))
        sql = f"INSERT INTO decisions ({', '.join(cols)}) VALUES ({placeholders})"
        with self.connect() as conn:
            cur = conn.execute(sql, [payload[c] for c in cols])
            return int(cur.lastrowid)

    def insert_order(self, payload: Dict[str, Any]) -> int:
        cols = list(payload.keys())
        placeholders = ", ".join(["?"] * len(cols))
        sql = f"INSERT INTO orders_paper ({', '.join(cols)}) VALUES ({placeholders})"
        with self.connect() as conn:
            cur = conn.execute(sql, [payload[c] for c in cols])
            return int(cur.lastrowid)

    def log_error(self, scenario: str, severity: str, message: str, recovered: bool = True) -> int:
        with self.connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO error_logs (created_utc, scenario, severity, message, recovered)
                VALUES (?, ?, ?, ?, ?)
                """,
                (datetime.now(timezone.utc).isoformat(), scenario, severity, message, 1 if recovered else 0),
            )
            return int(cur.lastrowid)

    def get_decisions(self, limit: int = 30, mode: Optional[str] = None) -> List[Dict[str, Any]]:
        with self.connect() as conn:
            if mode:
                rows = conn.execute(
                    "SELECT * FROM decisions WHERE mode = ? ORDER BY id DESC LIMIT ?",
                    (mode, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM decisions ORDER BY id DESC LIMIT ?",
                    (limit,),
                ).fetchall()
            return [dict(r) for r in rows]

    def get_orders(self, limit: int = 30, mode: Optional[str] = None) -> List[Dict[str, Any]]:
        with self.connect() as conn:
            if mode:
                rows = conn.execute(
                    "SELECT * FROM orders_paper WHERE mode = ? ORDER BY id DESC LIMIT ?",
                    (mode, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM orders_paper ORDER BY id DESC LIMIT ?",
                    (limit,),
                ).fetchall()
            return [dict(r) for r in rows]

    def get_errors(self, limit: int = 20) -> List[Dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute("SELECT * FROM error_logs ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
            return [dict(r) for r in rows]

    def get_equity_curve(self, mode: Optional[str] = None, limit: int = 100) -> List[Dict[str, Any]]:
        with self.connect() as conn:
            if mode:
                rows = conn.execute(
                    "SELECT id, candle_close_time, equity_after, close_price, final_action, mode FROM decisions WHERE mode = ? ORDER BY id ASC LIMIT ?",
                    (mode, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT id, candle_close_time, equity_after, close_price, final_action, mode FROM decisions ORDER BY id ASC LIMIT ?",
                    (limit,),
                ).fetchall()
            return [dict(r) for r in rows]
