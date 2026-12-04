"""Cliente genérico e resiliente para extração de dados via API MicroSys CRM.

Elimina duplicação de código entre imobiliárias que compartilham o mesmo backend Solr.
"""

import datetime
import logging
import math
import time
from typing import Optional

import pandas as pd
import requests

from src.config import AgencyConfig

logger = logging.getLogger(__name__)


class MicroSysScraper:
    """Cliente unificado para extração de anúncios do CRM MicroSys."""

    def __init__(self, agency: AgencyConfig):
        self.agency = agency
        self.headers = agency.get_headers()
        self.base_payload = agency.get_payload()

    def get_total_records(self, timeout: int = 15) -> int:
        """Consulta o endpoint para determinar a quantidade total de anúncios disponíveis."""
        payload = self.base_payload.copy()
        payload["start"] = 0
        payload["numRows"] = 1

        try:
            resp = requests.post(
                self.agency.api_url,
                headers=self.headers,
                json=payload,
                timeout=timeout,
            )
            resp.raise_for_status()
            data = resp.json()
            total = data.get("response", {}).get("numFound", 0)
            logger.info(f"[{self.agency.name}] Total de anúncios encontrados no CRM: {total}")
            return total
        except Exception as e:
            logger.error(f"[{self.agency.name}] Erro ao obter total de anúncios: {e}")
            raise

    def extract(
        self,
        batch_size: int = 100,
        delay_seconds: float = 0.8,
        max_retries: int = 3,
        force_reload: bool = False,
    ) -> pd.DataFrame:
        """Extrai todos os registros de imóveis paginando pela API Solr.

        Se force_reload for False e o arquivo raw já existir localmente, carrega-o diretamente.
        """
        if not force_reload and self.agency.raw_path.exists():
            logger.info(
                f"[{self.agency.name}] Arquivo bruto já existe em {self.agency.raw_path}. "
                "Carregando do disco (use force_reload=True para re-extrair via rede)."
            )
            return pd.read_csv(self.agency.raw_path, low_memory=False)

        total_anuncios = self.get_total_records()
        if total_anuncios == 0:
            logger.warning(f"[{self.agency.name}] Nenhum anúncio reportado pela API.")
            return pd.DataFrame()

        total_lotes = math.ceil(total_anuncios / batch_size)
        registros = []
        data_coleta = datetime.datetime.now(datetime.timezone.utc).isoformat()

        logger.info(
            f"[{self.agency.name}] Iniciando extração: {total_anuncios} anúncios em {total_lotes} lotes de {batch_size}."
        )

        for lote in range(total_lotes):
            offset = lote * batch_size
            payload = self.base_payload.copy()
            payload["start"] = offset
            payload["numRows"] = batch_size

            sucesso = False
            for tentativa in range(1, max_retries + 1):
                try:
                    resp = requests.post(
                        self.agency.api_url,
                        headers=self.headers,
                        json=payload,
                        timeout=25,
                    )
                    if resp.status_code == 200:
                        docs = resp.json().get("response", {}).get("docs", [])
                        if docs:
                            registros.extend(docs)
                        sucesso = True
                        logger.info(
                            f"[{self.agency.name}] Lote {lote + 1:02d}/{total_lotes} concluído | "
                            f"Total acumulado: {len(registros)}"
                        )
                        break
                    else:
                        logger.warning(
                            f"[{self.agency.name}] Lote {lote + 1} (tentativa {tentativa}/{max_retries}): "
                            f"HTTP {resp.status_code}"
                        )
                except Exception as e:
                    logger.warning(
                        f"[{self.agency.name}] Exceção no lote {lote + 1} (tentativa {tentativa}/{max_retries}): {e}"
                    )

                time.sleep(1.5 * tentativa)

            if not sucesso:
                logger.error(
                    f"[{self.agency.name}] Falha persistente no lote {lote + 1} (offset={offset}) "
                    f"após {max_retries} tentativas."
                )

            time.sleep(delay_seconds)

        df_raw = pd.DataFrame(registros)
        df_raw["origem_imobiliaria"] = self.agency.name
        df_raw["data_extracao_utc"] = data_coleta

        # Persistência segura da camada Raw
        self.agency.raw_path.parent.mkdir(parents=True, exist_ok=True)
        df_raw.to_csv(self.agency.raw_path, index=False, encoding="utf-8")
        logger.info(
            f"[{self.agency.name}] Extração concluída: {len(df_raw)} registros brutos salvos em {self.agency.raw_path}"
        )

        return df_raw
