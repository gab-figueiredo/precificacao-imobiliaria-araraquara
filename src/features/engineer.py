"""Engenharia de features geoespaciais, econômicas e estruturais para o modelo preditivo."""

import logging
from typing import List, Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler

from src.config import CENTRO_ARARAQUARA_LAT, CENTRO_ARARAQUARA_LON

logger = logging.getLogger(__name__)


def calcular_distancia_haversine(
    lat1: pd.Series, lon1: pd.Series, lat2: float, lon2: float
) -> pd.Series:
    """Calcula a distância geodésica em quilômetros via fórmula de Haversine."""
    # Raio médio da Terra em km
    r = 6371.0
    lat1_rad = np.radians(lat1)
    lon1_rad = np.radians(lon1)
    lat2_rad = np.radians(lat2)
    lon2_rad = np.radians(lon2)

    dlat = lat2_rad - lat1_rad
    dlon = lon2_rad - lon1_rad

    a = (
        np.sin(dlat / 2.0) ** 2
        + np.cos(lat1_rad) * np.cos(lat2_rad) * np.sin(dlon / 2.0) ** 2
    )
    c = 2.0 * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))
    return r * c


class FeatureEngineer:
    """Adiciona variáveis derivadas e constrói o pré-processador Scikit-Learn."""

    def __init__(self):
        self.num_cols: List[str] = [
            "area_m2",
            "area_terreno_m2",
            "quartos",
            "banheiros",
            "garagens",
            "valor_condominio",
            "valor_iptu",
            "dist_centro_km",
            "area_por_quarto",
            "banheiros_por_quarto",
            "garagens_por_quarto",
            "encargo_total",
            "encargo_por_m2",
        ]
        self.cat_cols: List[str] = ["tipo", "subtipo", "bairro"]
        self.bin_cols: List[str] = [
            "tem_garagem",
            "tem_condominio",
            "tem_iptu",
            "tem_geoloc",
        ]

    def add_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Enriquece o DataFrame com features espaciais, razões estruturais e indicadoras."""
        df_feat = df.copy()

        # 1. Tratamento e Imputação Geoespacial
        has_geo = df_feat["latitude"].notna() & df_feat["longitude"].notna()
        df_feat["tem_geoloc"] = has_geo.astype(int)

        # Distância ao Marco Zero (Centro de Araraquara)
        # Para registros sem GPS, imputamos temporariamente as coordenadas do centro para a distância
        lat_fill = df_feat["latitude"].fillna(CENTRO_ARARAQUARA_LAT)
        lon_fill = df_feat["longitude"].fillna(CENTRO_ARARAQUARA_LON)
        df_feat["dist_centro_km"] = calcular_distancia_haversine(
            lat_fill, lon_fill, CENTRO_ARARAQUARA_LAT, CENTRO_ARARAQUARA_LON
        )

        # 2. Razões estruturais e de densidade
        q_safe = np.maximum(df_feat["quartos"].values, 1.0)
        df_feat["area_por_quarto"] = df_feat["area_m2"] / q_safe
        df_feat["banheiros_por_quarto"] = df_feat["banheiros"] / q_safe
        df_feat["garagens_por_quarto"] = df_feat["garagens"] / q_safe

        # 3. Encargos mensais consolidados
        condo = df_feat["valor_condominio"].fillna(0.0)
        iptu = df_feat["valor_iptu"].fillna(0.0)
        df_feat["encargo_total"] = condo + iptu
        df_feat["encargo_por_m2"] = df_feat["encargo_total"] / np.maximum(df_feat["area_m2"], 15.0)

        # 4. Indicadores binários
        df_feat["tem_garagem"] = (df_feat["garagens"] > 0).astype(int)
        df_feat["tem_condominio"] = (condo > 0).astype(int)
        df_feat["tem_iptu"] = (iptu > 0).astype(int)

        return df_feat

    def build_preprocessor(self) -> ColumnTransformer:
        """Cria o pipeline Scikit-Learn de transformação e normalização de variáveis."""
        num_transformer = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", RobustScaler()),
            ]
        )

        cat_transformer = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="constant", fill_value="Outros")),
                ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]
        )

        bin_transformer = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="constant", fill_value=0)),
            ]
        )

        preprocessor = ColumnTransformer(
            transformers=[
                ("num", num_transformer, self.num_cols),
                ("cat", cat_transformer, self.cat_cols),
                ("bin", bin_transformer, self.bin_cols),
            ],
            remainder="drop",
        )

        return preprocessor

    def prepare_xy(
        self, df: pd.DataFrame, target_col: str = "preco_mediana"
    ) -> Tuple[pd.DataFrame, np.ndarray, np.ndarray]:
        """Prepara a matriz de atributos X, o vetor-alvo original y e o alvo transformado em log."""
        df_feat = self.add_features(df)

        if target_col not in df_feat.columns:
            target_col = "preco_anunciado"

        # Filtro de sanidade para o target
        valid_mask = (df_feat[target_col] > 10000) & (df_feat["area_m2"] >= 15)
        df_clean = df_feat[valid_mask].copy()

        all_feature_cols = self.num_cols + self.cat_cols + self.bin_cols
        X = df_clean[all_feature_cols].copy()
        y = df_clean[target_col].values
        y_log = np.log1p(y)

        logger.info(f"Dados preparados: {len(X)} amostras e {len(all_feature_cols)} features iniciais.")
        return X, y, y_log
