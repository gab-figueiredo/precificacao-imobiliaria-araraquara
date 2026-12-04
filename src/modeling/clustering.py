"""Módulo de Clusterização Espacial e Econômica para Segmentação do Mercado Imobiliário.

Segmenta o município de Araraquara/SP em submercados e zonas de valor utilizando
o algoritmo K-Means aplicado sobre latitude, longitude e preço por metro quadrado.
"""

import logging
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

from src.config import (
    CANONICAL_CLUSTERED_CSV_PATH,
    CANONICAL_CLUSTERED_PATH,
    CANONICAL_PARQUET_PATH,
    CENTRO_ARARAQUARA_LAT,
    CENTRO_ARARAQUARA_LON,
    KMEANS_MODEL_PATH,
    MODELS_DIR,
)

logger = logging.getLogger(__name__)


class PropertyClusterer:
    """Segmenta o mercado imobiliário em submercados espaciais e faixas de valor."""

    def __init__(self, n_clusters: int = 4, random_state: int = 42):
        self.n_clusters = n_clusters
        self.random_state = random_state
        self.scaler = StandardScaler()
        self.kmeans = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=10)
        self.feature_cols: List[str] = ["latitude", "longitude", "preco_por_m2"]
        self.cluster_profiles: Dict[int, Dict[str, Any]] = {}
        self.bairro_coords: Dict[str, Tuple[float, float]] = {}

    def _clean_and_impute_coords(self, df: pd.DataFrame) -> pd.DataFrame:
        """Trata coordenadas inválidas e imputa valores ausentes pela mediana do bairro."""
        df_geo = df.copy()

        # Limites geográficos válidos para a região de Araraquara
        valid_geo = (
            (df_geo["latitude"] >= -22.1)
            & (df_geo["latitude"] <= -21.5)
            & (df_geo["longitude"] >= -48.5)
            & (df_geo["longitude"] <= -47.8)
        )
        df_geo.loc[~valid_geo, ["latitude", "longitude"]] = np.nan

        # Mapeamento do centroide mediano de cada bairro
        bairro_medians = df_geo.groupby("bairro")[["latitude", "longitude"]].median()
        for b_name, row in bairro_medians.iterrows():
            lat = row["latitude"] if pd.notna(row["latitude"]) else CENTRO_ARARAQUARA_LAT
            lon = row["longitude"] if pd.notna(row["longitude"]) else CENTRO_ARARAQUARA_LON
            self.bairro_coords[str(b_name).strip().title()] = (float(lat), float(lon))

        # Imputa coordenadas faltantes
        lat_imputed = df_geo["bairro"].map(lambda b: self.bairro_coords.get(str(b).strip().title(), (CENTRO_ARARAQUARA_LAT, CENTRO_ARARAQUARA_LON))[0])
        lon_imputed = df_geo["bairro"].map(lambda b: self.bairro_coords.get(str(b).strip().title(), (CENTRO_ARARAQUARA_LAT, CENTRO_ARARAQUARA_LON))[1])

        df_geo["latitude"] = df_geo["latitude"].fillna(lat_imputed)
        df_geo["longitude"] = df_geo["longitude"].fillna(lon_imputed)

        return df_geo

    def _generate_cluster_profiles(self, df: pd.DataFrame) -> Dict[int, Dict[str, Any]]:
        """Gera nomes e descrições analíticas baseadas no preço/m² e posicionamento espacial."""
        profiles = {}
        cluster_stats = []

        for c_id in range(self.n_clusters):
            sub = df[df["cluster"] == c_id]
            preco_m2_medio = float(sub["preco_por_m2"].mean())
            preco_m2_mediana = float(sub["preco_por_m2"].median())
            lat_media = float(sub["latitude"].mean())
            lon_media = float(sub["longitude"].mean())
            top_bairros = sub["bairro"].value_counts().head(4).index.tolist()
            imoveis_qtd = len(sub)

            cluster_stats.append({
                "cluster_id": c_id,
                "preco_m2_medio": preco_m2_medio,
                "preco_m2_mediana": preco_m2_mediana,
                "lat_media": lat_media,
                "lon_media": lon_media,
                "top_bairros": top_bairros,
                "qtd": imoveis_qtd,
            })

        # Ordena do maior valor de metro quadrado para o menor para rotulação semântica
        cluster_stats_sorted = sorted(cluster_stats, key=lambda x: x["preco_m2_medio"], reverse=True)

        tier_names = [
            ("Zona Nobre / Alto Padrão", "Região de maior valorização imobiliária da cidade, concentrando condomínios fechados e bairros de alta renda."),
            ("Zona Intermediária Superior / Oeste", "Submercado consolidado de classe média-alta com boa infraestrutura urbana e valorização contínua."),
            ("Zona Central / Média Densidade", "Eixo central e bairros tradicionais com alta oferta de serviços, comércio e tipologia mista."),
            ("Zona Leste / Periférica Econômica", "Bairros residenciais populares e polos de expansão urbana com tickets médios e metro quadrado acessíveis."),
            ("Zona Norte / Popular", "Setor econômico e bairros periféricos voltados ao segmento popular com grande demanda de primeiro imóvel."),
        ]

        for rank, stat in enumerate(cluster_stats_sorted):
            name, desc = tier_names[min(rank, len(tier_names) - 1)]
            c_id = stat["cluster_id"]
            profiles[c_id] = {
                "nome_cluster": f"{name} (Cluster {c_id})",
                "titulo_curto": name,
                "descricao": desc,
                "preco_m2_medio": round(stat["preco_m2_medio"], 2),
                "preco_m2_mediana": round(stat["preco_m2_mediana"], 2),
                "principais_bairros": stat["top_bairros"],
                "total_imoveis": stat["qtd"],
                "centroide_lat": round(stat["lat_media"], 4),
                "centroide_lon": round(stat["lon_media"], 4),
            }

        return profiles

    def train_and_segment(self, df_canonical: Optional[pd.DataFrame] = None) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """Treina o K-Means, serializa o modelo e salva a base canônica enriquecida com clusters."""
        if df_canonical is None:
            if not CANONICAL_PARQUET_PATH.exists():
                raise FileNotFoundError(
                    f"Arquivo canônico não encontrado em {CANONICAL_PARQUET_PATH}. "
                    "Execute a desduplicação primeiro."
                )
            df_canonical = pd.read_parquet(CANONICAL_PARQUET_PATH)

        logger.info(f"Iniciando clusterização K-Means para {len(df_canonical)} imóveis...")
        df = df_canonical.copy()

        # 1. Cálculo do preço por metro quadrado
        if "preco_por_m2" not in df.columns:
            target_price = df["preco_mediana"] if "preco_mediana" in df.columns else df["preco_anunciado"]
            df["preco_por_m2"] = target_price / np.maximum(df["area_m2"], 15.0)

        # 2. Tratamento e imputação espacial
        df_geo = self._clean_and_impute_coords(df)

        # 3. Preparação das features para o K-Means
        X = df_geo[self.feature_cols].copy()
        X_scaled = self.scaler.fit_transform(X)

        # 4. Treinamento do K-Means
        self.kmeans.fit(X_scaled)
        df_geo["cluster"] = self.kmeans.labels_

        # 5. Perfis analíticos dos clusters
        self.cluster_profiles = self._generate_cluster_profiles(df_geo)
        df_geo["cluster_nome"] = df_geo["cluster"].map(lambda c: self.cluster_profiles[c]["titulo_curto"])

        # 6. Serialização do modelo
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        model_artifact = {
            "kmeans": self.kmeans,
            "scaler": self.scaler,
            "feature_cols": self.feature_cols,
            "cluster_profiles": self.cluster_profiles,
            "bairro_coords": self.bairro_coords,
            "n_clusters": self.n_clusters,
        }
        joblib.dump(model_artifact, KMEANS_MODEL_PATH)
        logger.info(f"Modelo K-Means serializado com sucesso em: {KMEANS_MODEL_PATH}")

        # 7. Persistência da versão analítica enriquecida
        CANONICAL_CLUSTERED_PATH.parent.mkdir(parents=True, exist_ok=True)
        df_geo.to_parquet(CANONICAL_CLUSTERED_PATH, index=False)
        df_geo.to_csv(CANONICAL_CLUSTERED_CSV_PATH, index=False, encoding="utf-8")
        logger.info(f"Base canônica com clusters salva em: {CANONICAL_CLUSTERED_PATH}")

        for c_id, prof in self.cluster_profiles.items():
            logger.info(
                f" - {prof['nome_cluster']}: {prof['total_imoveis']} imóveis | "
                f"Preço/m² Médio: R$ {prof['preco_m2_medio']:,.2f} | Bairros: {', '.join(prof['principais_bairros'][:3])}"
            )

        return df_geo, model_artifact

    @classmethod
    def load_trained(cls, model_path: Optional[Any] = None) -> "PropertyClusterer":
        """Carrega uma instância já ajustada com o modelo salvo."""
        path = model_path or KMEANS_MODEL_PATH
        if not path.exists():
            raise FileNotFoundError(
                f"Modelo K-Means não encontrado em {path}. Execute o treinamento de clustering primeiro."
            )
        artifact = joblib.load(path)
        instance = cls(n_clusters=artifact["n_clusters"])
        instance.kmeans = artifact["kmeans"]
        instance.scaler = artifact["scaler"]
        instance.feature_cols = artifact["feature_cols"]
        instance.cluster_profiles = artifact["cluster_profiles"]
        instance.bairro_coords = artifact["bairro_coords"]
        return instance

    def predict_cluster(
        self,
        preco_por_m2: float,
        latitude: Optional[float] = None,
        longitude: Optional[float] = None,
        bairro: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Classifica um novo imóvel no cluster correspondente e retorna o perfil regional."""
        lat = latitude
        lon = longitude

        # Se coordenadas não informadas, utiliza a mediana histórica do bairro ou o centro
        if lat is None or lon is None or np.isnan(lat) or np.isnan(lon):
            if bairro:
                b_clean = str(bairro).strip().title()
                lat, lon = self.bairro_coords.get(b_clean, (CENTRO_ARARAQUARA_LAT, CENTRO_ARARAQUARA_LON))
            else:
                lat, lon = CENTRO_ARARAQUARA_LAT, CENTRO_ARARAQUARA_LON

        input_data = pd.DataFrame(
            [[lat, lon, float(preco_por_m2)]],
            columns=self.feature_cols,
        )
        scaled_input = self.scaler.transform(input_data)
        cluster_id = int(self.kmeans.predict(scaled_input)[0])

        profile = self.cluster_profiles.get(cluster_id, {}).copy()
        profile["cluster_id"] = cluster_id
        profile["latitude_utilizada"] = lat
        profile["longitude_utilizada"] = lon
        profile["preco_m2_analisado"] = preco_por_m2

        return profile


def run_clustering_module():
    """Função executora direta para chamada via linha de comando ou pipeline."""
    clusterer = PropertyClusterer(n_clusters=4)
    df_clustered, _ = clusterer.train_and_segment()
    return df_clustered


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - [%(levelname)s] - %(message)s")
    run_clustering_module()
