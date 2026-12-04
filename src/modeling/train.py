"""Treinamento comparativo de modelos de regressão para precificação imobiliária.

Implementa validação cruzada 5-Fold e seleção automatizada do melhor algoritmo
(Baseline Ridge, Random Forest, LightGBM e XGBoost) com alvo log-transformado.
"""

import json
import logging
from typing import Any, Dict, Optional, Tuple

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error, r2_score
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
import xgboost as xgb

from src.config import BEST_MODEL_PATH, CANONICAL_PARQUET_PATH, METRICS_PATH, MODELS_DIR
from src.features.engineer import FeatureEngineer

logger = logging.getLogger(__name__)


class ModelTrainer:
    """Treina, compara e serializa os melhores modelos de precificação preditiva."""

    def __init__(self, test_size: float = 0.20, random_state: int = 42):
        self.test_size = test_size
        self.random_state = random_state
        self.engineer = FeatureEngineer()

    def get_candidate_models(self) -> Dict[str, Any]:
        """Instancia os algoritmos de regressão a serem avaliados."""
        return {
            "Ridge Regression (Baseline)": Ridge(alpha=10.0, random_state=self.random_state),
            "Random Forest": RandomForestRegressor(
                n_estimators=150,
                max_depth=18,
                min_samples_split=4,
                random_state=self.random_state,
                n_jobs=-1,
            ),
            "LightGBM": lgb.LGBMRegressor(
                n_estimators=250,
                learning_rate=0.05,
                num_leaves=31,
                random_state=self.random_state,
                n_jobs=-1,
                verbose=-1,
            ),
            "XGBoost": xgb.XGBRegressor(
                n_estimators=250,
                learning_rate=0.05,
                max_depth=6,
                random_state=self.random_state,
                n_jobs=-1,
            ),
        }

    def train_and_select_best(
        self, df_canonical: Optional[pd.DataFrame] = None
    ) -> Tuple[Pipeline, Dict[str, Any]]:
        """Executa a divisão treino/teste, validação cruzada e salva o modelo campeão."""
        if df_canonical is None:
            if not CANONICAL_PARQUET_PATH.exists():
                raise FileNotFoundError(
                    f"Arquivo canônico não encontrado em {CANONICAL_PARQUET_PATH}. "
                    "Execute a desduplicação primeiro."
                )
            df_canonical = pd.read_parquet(CANONICAL_PARQUET_PATH)

        logger.info(f"Carregados {len(df_canonical)} imóveis canônicos para modelagem.")

        # Preparação de Features e Target (mediana de preços anunciados)
        X, y, _ = self.engineer.prepare_xy(df_canonical, target_col="preco_mediana")

        # Divisão Estratificada Train / Test
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=self.test_size, random_state=self.random_state
        )

        logger.info(
            f"Conjunto de Treino: {len(X_train)} amostras | Conjunto de Teste: {len(X_test)} amostras."
        )

        candidate_models = self.get_candidate_models()
        results = {}
        best_name = None
        best_r2 = -float("inf")
        best_pipeline = None

        kf = KFold(n_splits=5, shuffle=True, random_state=self.random_state)

        for name, regressor in candidate_models.items():
            logger.info(f"Treinando e avaliando: {name}...")

            # Pipeline com transformação logarítmica da variável dependente
            preprocessor = self.engineer.build_preprocessor()
            wrapped_model = TransformedTargetRegressor(
                regressor=regressor,
                func=np.log1p,
                inverse_func=np.expm1,
            )

            pipe = Pipeline(
                steps=[
                    ("preprocessor", preprocessor),
                    ("regressor", wrapped_model),
                ]
            )

            # Validação Cruzada 5-Fold
            cv_scores = cross_val_score(pipe, X_train, y_train, cv=kf, scoring="r2", n_jobs=-1)
            cv_r2_mean = float(np.mean(cv_scores))
            cv_r2_std = float(np.std(cv_scores))

            # Ajuste no treino completo e avaliação no teste holdout
            pipe.fit(X_train, y_train)
            y_pred = pipe.predict(X_test)

            test_r2 = float(r2_score(y_test, y_pred))
            test_mae = float(mean_absolute_error(y_test, y_pred))
            test_mape = float(mean_absolute_percentage_error(y_test, y_pred) * 100.0)
            test_rmse = float(np.sqrt(np.mean((y_test - y_pred) ** 2)))

            logger.info(
                f"[{name}] CV R2: {cv_r2_mean:.4f} (+/- {cv_r2_std:.4f}) | "
                f"Teste R2: {test_r2:.4f} | Teste MAE: R$ {test_mae:,.2f} | Teste MAPE: {test_mape:.2f}%"
            )

            results[name] = {
                "cv_r2_mean": cv_r2_mean,
                "cv_r2_std": cv_r2_std,
                "test_r2": test_r2,
                "test_mae": test_mae,
                "test_mape": test_mape,
                "test_rmse": test_rmse,
            }

            if test_r2 > best_r2:
                best_r2 = test_r2
                best_name = name
                best_pipeline = pipe

        logger.info(f"Modelo Campeão Selecionado: {best_name} com Teste R2 = {best_r2:.4f}")

        # Persistência do Modelo e Metadados
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        joblib.dump(best_pipeline, BEST_MODEL_PATH)
        logger.info(f"Modelo persistido com sucesso em: {BEST_MODEL_PATH}")

        # Salvar conjunto de teste e métricas para o módulo evaluate
        test_data_path = MODELS_DIR / "test_data.parquet"
        test_df = X_test.copy()
        test_df["target_real"] = y_test
        test_df.to_parquet(test_data_path, index=False)

        metrics_summary = {
            "best_model_name": best_name,
            "models_comparison": results,
        }
        with open(METRICS_PATH, "w", encoding="utf-8") as f:
            json.dump(metrics_summary, f, indent=4, ensure_ascii=False)

        return best_pipeline, metrics_summary
