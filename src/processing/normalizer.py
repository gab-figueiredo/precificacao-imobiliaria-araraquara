"""Módulo de normalização e padronização do schema canônico das imobiliárias."""

import logging
from typing import Optional, Tuple

import numpy as np
import pandas as pd

from src.config import AgencyConfig, MIN_VALID_AREA, RESIDENTIAL_CATEGORIES

logger = logging.getLogger(__name__)


def parse_coordenadas(valor: object) -> Tuple[float, float]:
    """Converte valor de latitude e longitude do CRM ('lat,lon') em tupla de floats."""
    if pd.isna(valor) or not isinstance(valor, str) or "," not in valor:
        return np.nan, np.nan
    try:
        lat, lon = valor.split(",")
        lat_f, lon_f = float(lat.strip()), float(lon.strip())
        # Validação básica de limites geográficos do estado de SP / Araraquara
        if -25.0 <= lat_f <= -19.0 and -53.0 <= lon_f <= -44.0:
            return lat_f, lon_f
        return np.nan, np.nan
    except Exception:
        return np.nan, np.nan


class DataNormalizer:
    """Padroniza e limpa os dados brutos de imobiliárias no schema canônico analítico."""

    def __init__(self, agency: AgencyConfig):
        self.agency = agency

    def normalize(self, df_raw: Optional[pd.DataFrame] = None) -> pd.DataFrame:
        """Processa os dados brutos da imobiliária e salva nas camadas Processed (Parquet e CSV)."""
        if df_raw is None:
            if not self.agency.raw_path.exists():
                raise FileNotFoundError(
                    f"Arquivo raw não encontrado: {self.agency.raw_path}. Execute a extração primeiro."
                )
            df_raw = pd.read_csv(self.agency.raw_path, low_memory=False)

        logger.info(f"[{self.agency.name}] Normalizando {len(df_raw)} registros brutos...")

        # 1. Filtro de escopo residencial urbano
        df = df_raw[df_raw["namCategory"].isin(RESIDENTIAL_CATEGORIES)].copy()

        # 2. Features estruturais e atributos físicos
        # prop_char_95: Área útil/privativa; prop_char_2: Área total/terreno
        area_util = pd.to_numeric(df.get("prop_char_95"), errors="coerce")
        area_total = pd.to_numeric(df.get("prop_char_2"), errors="coerce")
        df["area_m2"] = area_util.fillna(area_total)
        df["area_terreno_m2"] = area_total

        df["quartos"] = pd.to_numeric(df.get("totalRooms"), errors="coerce").fillna(0)
        df["garagens"] = pd.to_numeric(df.get("totalGarages"), errors="coerce").fillna(0)
        # prop_char_5: Quantidade de banheiros
        banheiros = pd.to_numeric(df.get("prop_char_5"), errors="coerce")
        df["banheiros"] = banheiros.fillna(1.0)

        # 3. Encargos e Despesas
        df["valor_condominio"] = pd.to_numeric(df.get("valCondominium"), errors="coerce")
        df["valor_iptu"] = pd.to_numeric(df.get("valMonthIptu"), errors="coerce")
        df["preco_anunciado"] = pd.to_numeric(df.get("valSales"), errors="coerce")

        # 4. Coordenadas Geográficas
        if "latitudeAndLongitude" in df.columns:
            coords = df["latitudeAndLongitude"].apply(parse_coordenadas)
            df["latitude"] = [c[0] for c in coords]
            df["longitude"] = [c[1] for c in coords]
        else:
            df["latitude"] = pd.to_numeric(df.get("latitude"), errors="coerce")
            df["longitude"] = pd.to_numeric(df.get("longitude"), errors="coerce")

        # 5. Condomínio e identificador de origem
        df["condominio_nome"] = df.get("namCondominium", pd.Series(dtype=object))
        df["origem"] = self.agency.name
        df["id_imovel_origem"] = df.get("idtProperty", pd.Series(dtype=object))

        # Schema canônico intermediário
        colunas_map = {
            "id_imovel_origem": "id_imovel",
            "origem": "origem",
            "namCategory": "tipo",
            "namSubCategory": "subtipo",
            "namDistrict": "bairro",
            "condominio_nome": "condominio",
            "preco_anunciado": "preco_anunciado",
            "valor_condominio": "valor_condominio",
            "valor_iptu": "valor_iptu",
            "area_m2": "area_m2",
            "area_terreno_m2": "area_terreno_m2",
            "quartos": "quartos",
            "banheiros": "banheiros",
            "garagens": "garagens",
            "latitude": "latitude",
            "longitude": "longitude",
        }

        colunas_presentes = [c for c in colunas_map.keys() if c in df.columns]
        df_proc = df[colunas_presentes].rename(columns=colunas_map)

        # 6. Regras de integridade
        df_clean = df_proc[
            (df_proc["preco_anunciado"] > 0)
            & (df_proc["area_m2"] >= MIN_VALID_AREA)
            & (df_proc["bairro"].notna())
        ].copy()

        # Normalização textual
        for col in ["tipo", "subtipo", "bairro"]:
            if col in df_clean.columns:
                df_clean[col] = df_clean[col].astype(str).str.strip().str.title()

        if "condominio" in df_clean.columns:
            df_clean["condominio"] = (
                df_clean["condominio"].fillna("").astype(str).str.strip().str.title()
            )

        # 7. Gravação persistente (dual format)
        self.agency.processed_parquet_path.parent.mkdir(parents=True, exist_ok=True)
        df_clean.to_parquet(self.agency.processed_parquet_path, index=False)
        df_clean.to_csv(self.agency.processed_csv_path, index=False, encoding="utf-8")

        logger.info(
            f"[{self.agency.name}] Processamento concluído: {len(df_clean)} registros residenciais válidos."
        )
        logger.info(f"[{self.agency.name}] Parquet: {self.agency.processed_parquet_path}")

        return df_clean
