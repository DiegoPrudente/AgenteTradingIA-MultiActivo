from dataclasses import dataclass, asdict
from pathlib import Path
import os
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

MODELS_DIR = BASE_DIR / "models"
DATA_DIR = BASE_DIR / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)


@dataclass(frozen=True)
class RiskSettings:
    initial_capital_usdt: float = float(os.getenv("PAPER_INITIAL_CAPITAL_USDT", "50000.0"))
    max_position_pct: float = float(os.getenv("RISK_MAX_POSITION_PCT", "0.50"))
    stop_loss_pct: float = float(os.getenv("RISK_STOP_LOSS_PCT", "0.02"))
    take_profit_pct: float = float(os.getenv("RISK_TAKE_PROFIT_PCT", "0.035"))
    max_daily_loss_pct: float = float(os.getenv("RISK_MAX_DAILY_LOSS_PCT", "0.03"))
    commission_rate: float = float(os.getenv("PAPER_COMMISSION_RATE", "0.001"))
    slippage_rate: float = float(os.getenv("PAPER_SLIPPAGE_RATE", "0.0002"))
    signal_threshold_delta: float = float(os.getenv("MODEL_THRESHOLD_DELTA", "0.0020"))
    max_data_age_seconds: int = int(os.getenv("MAX_DATA_AGE_SECONDS", "172800"))
    allow_short_selling: bool = False
    allow_leverage: bool = False
    strategy_direction: str = "SOLO_LONG"

    def to_dict(self):
        return asdict(self)


class AppSettings:
    # Bloqueo absoluto de órdenes reales en MEXC (exigencia de la rúbrica y Sec. 14-15)
    ALLOW_REAL_TRADING: bool = False
    VERSION: str = "0.2.0"

    # Clave privada de autenticación para el Gateway del backend/LLM y controles del agente
    AGENT_API_KEY: str = os.getenv("AGENT_API_KEY", "")

    # Ollama Local (estrictamente localhost)
    OLLAMA_URL: str = os.getenv("OLLAMA_URL", "http://localhost:11434/api/generate")
    OLLAMA_MODEL: str = os.getenv("OLLAMA_MODEL", "llama3.2")

    # Mercado MEXC público (solo lectura, sin claves de trading)
    MEXC_BASE_URL: str = "https://api.mexc.com"
    DEFAULT_SYMBOL: str = os.getenv("DEFAULT_SYMBOL", "BTCUSDT")
    DEFAULT_INTERVAL: str = os.getenv("DEFAULT_INTERVAL", "1d")
    CYCLE_SECONDS: int = int(os.getenv("AGENT_CYCLE_SECONDS", "60"))

    # Persistencia SQLite
    DB_PATH: Path = Path(os.getenv("AGENT_DB_PATH", str(DATA_DIR / "agent_paper.sqlite")))

    RISK: RiskSettings = RiskSettings()


settings = AppSettings()
