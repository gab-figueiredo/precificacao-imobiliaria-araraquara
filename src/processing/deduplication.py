"""Motor de identificação e consolidação de imóveis sobrepostos (desduplicação multi-imobiliária).

Preserva e analisa a divergência de preços de mercado entre imobiliárias que utilizam o mesmo CRM,
gerando a base canônica analítica e o relatório empírico de discrepância de valores.
"""

import logging
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from src.config import (
    AGENCIES,
    CANONICAL_CSV_PATH,
    CANONICAL_PARQUET_PATH,
    DUPLICATES_REPORT_PATH,
)

logger = logging.getLogger(__name__)


class PropertyDeduplicator:
    """Consolida imóveis multi-anunciados através de clusterização espacial e cadastral."""

    def __init__(self, geo_precision_decimals: int = 4, area_precision_decimals: int = 1):
        # 4 casas decimais ~ 11 metros de precisão geográfica
        self.geo_decimals = geo_precision_decimals
        self.area_decimals = area_precision_decimals

    def load_all_processed(self) -> pd.DataFrame:
        """Carrega e empilha as bases tratadas de todas as imobiliárias cadastradas."""
        dfs = []
        for key, agency in AGENCIES.items():
            if agency.processed_parquet_path.exists():
                df = pd.read_parquet(agency.processed_parquet_path)
            elif agency.processed_csv_path.exists():
                df = pd.read_csv(agency.processed_csv_path)
            else:
                logger.warning(
                    f"[{agency.name}] Base tratada não encontrada. Pule ou execute o normalizador."
                )
                continue

            if "origem" not in df.columns:
                df["origem"] = agency.name
            dfs.append(df)

        if not dfs:
            raise FileNotFoundError(
                "Nenhuma base processada encontrada em data/processed. Execute o normalizador primeiro."
            )

        combined = pd.concat(dfs, ignore_index=True)
        logger.info(f"Total combinado carregado: {len(combined)} registros de {len(dfs)} imobiliárias.")
        return combined

    def build_cluster_keys(self, df: pd.DataFrame) -> pd.Series:
        """Gera uma chave única de agrupamento baseada em coordenadas (se disponíveis) ou atributos físicos."""
        keys = []
        for _, row in df.iterrows():
            lat = row.get("latitude")
            lon = row.get("longitude")
            tipo = str(row.get("tipo", "")).strip().title()
            area = round(float(row.get("area_m2", 0)), self.area_decimals)
            quartos = int(round(float(row.get("quartos", 0))))

            if pd.notna(lat) and pd.notna(lon):
                lat_r = round(float(lat), self.geo_decimals)
                lon_r = round(float(lon), self.geo_decimals)
                key = f"GEO_{lat_r}_{lon_r}_{tipo}_{area}_{quartos}"
            else:
                bairro = str(row.get("bairro", "")).strip().title()
                banheiros = int(round(float(row.get("banheiros", 1))))
                garagens = int(round(float(row.get("garagens", 0))))
                condo = str(row.get("condominio", "")).strip().title()
                key = f"ATTR_{bairro}_{condo}_{tipo}_{area}_{quartos}_{banheiros}_{garagens}"

            keys.append(key)

        return pd.Series(keys, index=df.index)

    def consolidate(self, df_combined: Optional[pd.DataFrame] = None) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Agrupa os registros repetidos, calcula métricas de preço e gera o dataset canônico final."""
        if df_combined is None:
            df_combined = self.load_all_processed()

        logger.info("Iniciando identificação de imóveis duplicados entre imobiliárias...")
        df = df_combined.copy()
        df["cluster_key"] = self.build_cluster_keys(df)

        canonical_rows = []
        duplicate_records = []
        cluster_id = 1

        for _, group in df.groupby("cluster_key", sort=False):
            prop_id = f"PROP_{cluster_id:06d}"
            cluster_id += 1

            precos = group["preco_anunciado"].dropna().values
            p_mediana = float(np.median(precos)) if len(precos) > 0 else np.nan
            p_medio = float(np.mean(precos)) if len(precos) > 0 else np.nan
            p_min = float(np.min(precos)) if len(precos) > 0 else np.nan
            p_max = float(np.max(precos)) if len(precos) > 0 else np.nan
            p_spread_pct = ((p_max - p_min) / p_mediana * 100.0) if (p_mediana and p_mediana > 0) else 0.0

            imobiliarias = sorted(group["origem"].dropna().unique().tolist())
            imobiliarias_str = "; ".join(imobiliarias)

            precos_detalhe = []
            for _, r in group.iterrows():
                precos_detalhe.append(f"{r['origem']}: R$ {r['preco_anunciado']:,.2f}")
            precos_detalhe_str = " | ".join(precos_detalhe)

            # Imputação cruzada de dados cadastrais para maximizar completude
            area_m2 = float(group["area_m2"].median())
            area_terreno_m2 = float(group["area_terreno_m2"].dropna().max()) if group["area_terreno_m2"].notna().any() else 0.0
            quartos = float(group["quartos"].median())
            banheiros = float(group["banheiros"].dropna().max()) if group["banheiros"].notna().any() else 1.0
            garagens = float(group["garagens"].dropna().max()) if group["garagens"].notna().any() else 0.0

            # Encargos: pega o valor não-nulo ou mediana dos disponíveis
            condo_vals = group["valor_condominio"].dropna()
            valor_condominio = float(condo_vals.median()) if len(condo_vals) > 0 else 0.0

            iptu_vals = group["valor_iptu"].dropna()
            valor_iptu = float(iptu_vals.median()) if len(iptu_vals) > 0 else 0.0

            # Coordenadas geográficas
            lats = group["latitude"].dropna()
            lons = group["longitude"].dropna()
            latitude = float(lats.median()) if len(lats) > 0 else np.nan
            longitude = float(lons.median()) if len(lons) > 0 else np.nan

            # Categóricos: primeiro não nulo / modo
            tipo = group["tipo"].dropna().iloc[0] if group["tipo"].notna().any() else "Casas"
            subtipo = group["subtipo"].dropna().iloc[0] if group["subtipo"].notna().any() else "Padrão"
            bairro = group["bairro"].dropna().iloc[0] if group["bairro"].notna().any() else "Centro"
            condominio = group["condominio"].dropna().iloc[0] if "condominio" in group.columns and group["condominio"].notna().any() else ""

            row_canonical = {
                "id_canonico": prop_id,
                "tipo": tipo,
                "subtipo": subtipo,
                "bairro": bairro,
                "condominio": condominio,
                "preco_anunciado": p_mediana,  # Target padrão para regressão
                "preco_mediana": p_mediana,
                "preco_medio": p_medio,
                "preco_min": p_min,
                "preco_max": p_max,
                "preco_spread_pct": round(p_spread_pct, 2),
                "valor_condominio": valor_condominio,
                "valor_iptu": valor_iptu,
                "area_m2": area_m2,
                "area_terreno_m2": area_terreno_m2,
                "quartos": quartos,
                "banheiros": banheiros,
                "garagens": garagens,
                "latitude": latitude,
                "longitude": longitude,
                "qtd_anuncios": len(group),
                "qtd_imobiliarias": len(imobiliarias),
                "imobiliarias": imobiliarias_str,
            }
            canonical_rows.append(row_canonical)

            # Registro detalhado para o relatório de duplicidades
            if len(group) > 1 or len(imobiliarias) > 1:
                duplicate_records.append({
                    "id_canonico": prop_id,
                    "tipo": tipo,
                    "bairro": bairro,
                    "area_m2": area_m2,
                    "quartos": quartos,
                    "qtd_anuncios": len(group),
                    "qtd_imobiliarias": len(imobiliarias),
                    "imobiliarias": imobiliarias_str,
                    "preco_mediana": p_mediana,
                    "preco_min": p_min,
                    "preco_max": p_max,
                    "preco_spread_pct": round(p_spread_pct, 2),
                    "precos_por_imobiliaria": precos_detalhe_str,
                })

        df_canonical = pd.DataFrame(canonical_rows)
        df_duplicates = pd.DataFrame(duplicate_records)

        if not df_duplicates.empty:
            df_duplicates.sort_values(by="preco_spread_pct", ascending=False, inplace=True)

        # Gravação persistente
        CANONICAL_PARQUET_PATH.parent.mkdir(parents=True, exist_ok=True)
        df_canonical.to_parquet(CANONICAL_PARQUET_PATH, index=False)
        df_canonical.to_csv(CANONICAL_CSV_PATH, index=False, encoding="utf-8")
        df_duplicates.to_csv(DUPLICATES_REPORT_PATH, index=False, encoding="utf-8")

        total_props = len(df_canonical)
        total_dups = len(df_duplicates)
        pct_dups = (total_dups / total_props * 100.0) if total_props > 0 else 0.0

        logger.info(f"Consolidação concluída:")
        logger.info(f" - Total de imóveis físicos únicos (canônicos): {total_props}")
        logger.info(f" - Imóveis anunciados em múltiplas fontes: {total_dups} ({pct_dups:.1f}%)")
        logger.info(f" - Base canônica Parquet salva em: {CANONICAL_PARQUET_PATH}")
        logger.info(f" - Relatório de duplicidades salvo em: {DUPLICATES_REPORT_PATH}")

        return df_canonical, df_duplicates
