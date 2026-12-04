"""Módulo de inferência e precificação pontual de novos imóveis."""

import logging
from typing import Any, Dict, Optional

import joblib
import numpy as np
import pandas as pd

from src.config import BEST_MODEL_PATH, CENTRO_ARARAQUARA_LAT, CENTRO_ARARAQUARA_LON
from src.features.engineer import FeatureEngineer

logger = logging.getLogger(__name__)


class PropertyPricePredictor:
    """Realiza predições de valor de mercado para novos imóveis em Araraquara."""

    def __init__(self, model_path: Optional[Any] = None):
        self.model_path = model_path or BEST_MODEL_PATH
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Modelo treinado não encontrado em {self.model_path}. Execute o treinamento primeiro."
            )
        self.pipeline = joblib.load(self.model_path)
        self.engineer = FeatureEngineer()

    def predict(
        self,
        tipo: str,
        area_m2: float,
        bairro: str,
        quartos: float = 2.0,
        banheiros: float = 1.0,
        garagens: float = 1.0,
        subtipo: str = "Padrão",
        area_terreno_m2: Optional[float] = None,
        valor_condominio: float = 0.0,
        valor_iptu: float = 0.0,
        latitude: Optional[float] = None,
        longitude: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Calcula o valor de mercado estimado com base nos atributos fornecidos."""
        area_terreno = area_terreno_m2 if area_terreno_m2 is not None else area_m2
        lat = latitude if latitude is not None else CENTRO_ARARAQUARA_LAT
        lon = longitude if longitude is not None else CENTRO_ARARAQUARA_LON

        input_data = pd.DataFrame(
            [
                {
                    "tipo": str(tipo).strip().title(),
                    "subtipo": str(subtipo).strip().title(),
                    "bairro": str(bairro).strip().title(),
                    "area_m2": float(area_m2),
                    "area_terreno_m2": float(area_terreno),
                    "quartos": float(quartos),
                    "banheiros": float(banheiros),
                    "garagens": float(garagens),
                    "valor_condominio": float(valor_condominio),
                    "valor_iptu": float(valor_iptu),
                    "latitude": float(lat),
                    "longitude": float(lon),
                }
            ]
        )

        # Enriquece com features de engenharia
        enriched_df = self.engineer.add_features(input_data)

        # Seleciona as colunas necessárias na ordem esperada
        all_cols = self.engineer.num_cols + self.engineer.cat_cols + self.engineer.bin_cols
        X = enriched_df[all_cols]

        pred_val = float(self.pipeline.predict(X)[0])
        pred_val = max(pred_val, 10000.0)

        preco_m2 = pred_val / float(area_m2)
        faixa_inf = pred_val * 0.90
        faixa_sup = pred_val * 1.10

        return {
            "preco_estimado": round(pred_val, 2),
            "faixa_min_mercado": round(faixa_inf, 2),
            "faixa_max_mercado": round(faixa_sup, 2),
            "preco_m2_estimado": round(preco_m2, 2),
            "atributos_informados": {
                "tipo": tipo,
                "subtipo": subtipo,
                "bairro": bairro,
                "area_m2": area_m2,
                "quartos": quartos,
                "banheiros": banheiros,
                "garagens": garagens,
                "valor_condominio": valor_condominio,
                "valor_iptu": valor_iptu,
            },
        }
