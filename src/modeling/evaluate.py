"""Módulo de avaliação detalhada de performance do modelo imobiliário."""

import json
import logging
from typing import Dict

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    median_absolute_error,
    r2_score,
)

from src.config import BEST_MODEL_PATH, METRICS_PATH, MODELS_DIR

logger = logging.getLogger(__name__)


class ModelEvaluator:
    """Calcula e formata métricas estatísticas de avaliação de precificação imobiliária."""

    def __init__(self):
        self.model_path = BEST_MODEL_PATH
        self.test_data_path = MODELS_DIR / "test_data.parquet"

    def evaluate(self) -> Dict[str, float]:
        """Avalia o modelo campeão no conjunto de teste holdout e exibe relatório."""
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Modelo treinado não encontrado em {self.model_path}. Execute o treinamento primeiro."
            )
        if not self.test_data_path.exists():
            raise FileNotFoundError(
                f"Dados de teste não encontrados em {self.test_data_path}. Execute o treinamento primeiro."
            )

        pipeline = joblib.load(self.model_path)
        test_df = pd.read_parquet(self.test_data_path)

        y_true = test_df["target_real"].values
        X_test = test_df.drop(columns=["target_real"])

        y_pred = pipeline.predict(X_test)

        r2 = float(r2_score(y_true, y_pred))
        mae = float(mean_absolute_error(y_true, y_pred))
        mape = float(mean_absolute_percentage_error(y_true, y_pred) * 100.0)
        medae = float(median_absolute_error(y_true, y_pred))
        rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))

        erros_relativos = np.abs(y_true - y_pred) / y_true * 100.0
        acerto_10pct = float(np.mean(erros_relativos <= 10.0) * 100.0)
        acerto_20pct = float(np.mean(erros_relativos <= 20.0) * 100.0)

        metrics = {
            "r2_score": round(r2, 4),
            "rmse": round(rmse, 2),
            "mae": round(mae, 2),
            "mape_pct": round(mape, 2),
            "median_absolute_error": round(medae, 2),
            "acuracia_faixa_10pct": round(acerto_10pct, 2),
            "acuracia_faixa_20pct": round(acerto_20pct, 2),
            "total_amostras_teste": len(y_true),
        }

        print("\n" + "=" * 60)
        print("  RELATÓRIO DE AVALIAÇÃO DE PRECIFICAÇÃO IMOBILIÁRIA")
        print("=" * 60)
        print(f" R² (Coeficiente de Determinação): {r2:.4f}")
        print(f" RMSE (Raiz do Erro Quadrático Médio): R$ {rmse:,.2f}")
        print(f" MAE (Erro Médio Absoluto): R$ {mae:,.2f}")
        print(f" MedAE (Erro Mediano Absoluto): R$ {medae:,.2f}")
        print(f" MAPE (Erro Percentual Médio Absoluto): {mape:.2f}%")
        print(f" Imóveis previstos com erro <= 10%: {acerto_10pct:.2f}%")
        print(f" Imóveis previstos com erro <= 20%: {acerto_20pct:.2f}%")
        print("=" * 60 + "\n")

        # Atualiza métricas salvas em json
        if METRICS_PATH.exists():
            with open(METRICS_PATH, "r", encoding="utf-8") as f:
                data = json.load(f)
        else:
            data = {}

        data["detailed_test_metrics"] = metrics
        with open(METRICS_PATH, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=4, ensure_ascii=False)

        return metrics
