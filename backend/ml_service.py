import json
from pathlib import Path
from typing import Any, Dict, List
import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn


class ModeloLSTM(nn.Module):
    def __init__(self, n_vars: int = 1, hidden: int = 32, num_layers: int = 1, dropout: float = 0.1):
        super().__init__()
        self.lstm = nn.LSTM(input_size=n_vars, hidden_size=hidden, num_layers=num_layers, batch_first=True)
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        return self.fc(self.drop(out[:, -1, :])).squeeze(-1)


class MLModelService:
    """
    Carga el modelo LSTM y StandardScaler congelados del Avance 2/3 (Capítulo 8-9).
    Contrato de entrada: 20 rendimientos cerrados en orden cronológico [lag_19 ... lag_0].
    """

    def __init__(self, models_dir: Path):
        self.models_dir = Path(models_dir)
        manifest_path = self.models_dir / "model_manifest.json"
        self.manifest: Dict[str, Any] = json.loads(manifest_path.read_text(encoding="utf-8"))
        self.model_version: str = self.manifest["model_version"]
        self.feature_cols: List[str] = self.manifest["features_contract"]

        scaler_path = self.models_dir / self.manifest["scaler_file"]
        ckpt_path = self.models_dir / self.manifest["checkpoint_file"]

        self.scaler = joblib.load(scaler_path)
        self.model = ModeloLSTM(n_vars=1, hidden=32, num_layers=1, dropout=0.1)
        state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        self.model.load_state_dict(state)
        self.model.eval()

    def predict_from_lags(self, lags_chronological: np.ndarray) -> float:
        arr = np.asarray(lags_chronological, dtype=np.float32)
        if arr.shape != (20,):
            raise ValueError(f"Contrato de variables inválido: se esperaba (20,), se recibió {arr.shape}")
        if not np.isfinite(arr).all():
            raise ValueError("Los rezagos de entrada contienen NaN o Inf.")

        scaled = self.scaler.transform(arr.reshape(1, 20)).astype(np.float32)
        tensor = torch.tensor(scaled.reshape(1, 20, 1), dtype=torch.float32)
        with torch.no_grad():
            pred = float(self.model(tensor).item())
        if not np.isfinite(pred):
            raise ValueError("El modelo LSTM produjo una predicción no finita.")
        return pred

    def predict_latest_row(self, df_with_indicators: pd.DataFrame) -> float:
        valid = df_with_indicators.dropna(subset=self.feature_cols)
        if valid.empty:
            raise ValueError("No hay suficientes velas cerradas (>=21) para construir los 20 rezagos del modelo LSTM.")
        row = valid.iloc[-1]
        lags = row[self.feature_cols].to_numpy(dtype=np.float32)
        return self.predict_from_lags(lags)
