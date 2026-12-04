"""Módulo central de configurações e governança de dados do projeto.

Projeto Integrador IV - UNIVESP (Precificação Imobiliária de Araraquara/SP).
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

# Diretórios Raiz e Camadas de Dados (Padrão Medallion)
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
DATA_RAW_DIR = DATA_DIR / "raw"
DATA_PROCESSED_DIR = DATA_DIR / "processed"
DATA_CANONICAL_DIR = DATA_DIR / "canonical"
MODELS_DIR = DATA_DIR / "models"

# Garantir existência dos diretórios
for directory in [DATA_RAW_DIR, DATA_PROCESSED_DIR, DATA_CANONICAL_DIR, MODELS_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

# Coordenadas de Referência Urbana (Araraquara/SP)
# Praça Pedro de Toledo (Marco Zero / Centro Histórico e Comercial)
CENTRO_ARARAQUARA_LAT = -21.7944
CENTRO_ARARAQUARA_LON = -48.1764

# Configuração de Rede Padrão
DEFAULT_HEADERS = {
    "Accept": "application/json, text/plain, */*",
    "Accept-Language": "pt-BR,pt;q=0.9,en-US;q=0.8,en;q=0.7",
    "Content-Type": "application/json;charset=UTF-8",
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
    ),
}

# Payload Base do MicroSys CRM (Solr Backend)
DEFAULT_SOLR_PAYLOAD = {
    "type": "S",  # S = Sale (Venda)
    "place": None,
    "idtCityList": [],
    "idtDistrictList": [],
    "idtCondominiumList": [],
    "idtsCategories": [],
    "idtsSubCategories": [],
    "mapSubCategories": {},
    "rooms": None,
    "bathrooms": None,
    "garages": None,
    "characteristics": [],
    "condominiumCharacteristics": [],
    "fromPrice": None,
    "toPrice": None,
    "minArea": None,
    "maxArea": None,
    "usefulArea": False,
    "namStreet": None,
    "searchTotal": True,
    "searchPrevisionOutput": False,
    "flgRentByPeriod": False,
    "idtsCampaigns": [],
    "markersForm": [],
    "sortList": ["moreRecentsSales"],
}


@dataclass
class AgencyConfig:
    """Estrutura de configuração para imobiliárias atendidas pelo MicroSys CRM."""

    key: str
    name: str
    api_url: str
    referer: str
    raw_file_name: str
    processed_file_name: str
    custom_headers: Dict[str, str] = field(default_factory=dict)
    custom_payload: Dict[str, object] = field(default_factory=dict)

    def get_headers(self) -> Dict[str, str]:
        headers = DEFAULT_HEADERS.copy()
        headers["Referer"] = self.referer
        headers.update(self.custom_headers)
        return headers

    def get_payload(self) -> Dict[str, object]:
        payload = DEFAULT_SOLR_PAYLOAD.copy()
        payload.update(self.custom_payload)
        return payload

    @property
    def raw_path(self) -> Path:
        return DATA_RAW_DIR / self.raw_file_name

    @property
    def processed_parquet_path(self) -> Path:
        return DATA_PROCESSED_DIR / f"{self.processed_file_name}.parquet"

    @property
    def processed_csv_path(self) -> Path:
        return DATA_PROCESSED_DIR / f"{self.processed_file_name}.csv"


# Catálogo das Imobiliárias Ativas
AGENCIES: Dict[str, AgencyConfig] = {
    "borsari": AgencyConfig(
        key="borsari",
        name="Borsari Imóveis",
        api_url="https://www.borsariimoveis.com.br/api/service/consult",
        referer="https://www.borsariimoveis.com.br/comprar/todos",
        raw_file_name="imoveis_borsari_raw.csv",
        processed_file_name="imoveis_borsari_processed",
    ),
    "teddework": AgencyConfig(
        key="teddework",
        name="TeddeWork Imobiliária",
        api_url="https://www.twimobiliaria.com.br/api/service/consult",
        referer="https://www.twimobiliaria.com.br/comprar/todos",
        raw_file_name="imoveis_teddework_raw.csv",
        processed_file_name="imoveis_teddework_processed",
    ),
    "saopaulo": AgencyConfig(
        key="saopaulo",
        name="Imobiliária São Paulo",
        api_url="https://imobsaopaulo.com.br/api/service/consult",
        referer="https://imobsaopaulo.com.br/comprar/todos",
        raw_file_name="imoveis_saopaulo_raw.csv",
        processed_file_name="imoveis_saopaulo_processed",
    ),
}

# Parâmetros Canônicos do Pipeline
CANONICAL_PARQUET_PATH = DATA_CANONICAL_DIR / "imoveis_araraquara_canonical.parquet"
CANONICAL_CSV_PATH = DATA_CANONICAL_DIR / "imoveis_araraquara_canonical.csv"
CANONICAL_CLUSTERED_PATH = DATA_CANONICAL_DIR / "imoveis_araraquara_clustered.parquet"
CANONICAL_CLUSTERED_CSV_PATH = DATA_CANONICAL_DIR / "imoveis_araraquara_clustered.csv"
DUPLICATES_REPORT_PATH = DATA_CANONICAL_DIR / "relatorio_duplicidades.csv"
BEST_MODEL_PATH = MODELS_DIR / "best_model.joblib"
KMEANS_MODEL_PATH = MODELS_DIR / "kmeans_model.joblib"
METRICS_PATH = MODELS_DIR / "metrics.json"

# Categorias de Escopo Residencial
RESIDENTIAL_CATEGORIES = ["Casas", "Apartamentos"]
MIN_VALID_AREA = 15.0

