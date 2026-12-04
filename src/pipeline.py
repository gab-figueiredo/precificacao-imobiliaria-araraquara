"""Orquestrador do pipeline completo de Ciência de Dados e Machine Learning."""

import logging
from typing import Optional

from src.config import AGENCIES
from src.extraction.client import MicroSysScraper
from src.modeling.clustering import PropertyClusterer
from src.modeling.evaluate import ModelEvaluator
from src.modeling.train import ModelTrainer
from src.processing.deduplication import PropertyDeduplicator
from src.processing.normalizer import DataNormalizer


logger = logging.getLogger(__name__)


def run_extraction(agency_key: str = "all", force_reload: bool = False):
    """Executa a extração dos dados brutos via API MicroSys CRM."""
    logger.info("=== [ETAPA 1] EXTRAÇÃO DE DADOS VIA API ===")
    selected = (
        AGENCIES.values()
        if agency_key == "all"
        else [AGENCIES[agency_key]]
        if agency_key in AGENCIES
        else []
    )

    if not selected:
        raise ValueError(
            f"Imobiliária '{agency_key}' inválida. Escolha entre: {list(AGENCIES.keys())} ou 'all'."
        )

    for agency in selected:
        scraper = MicroSysScraper(agency)
        scraper.extract(force_reload=force_reload)


def run_processing(agency_key: str = "all"):
    """Normaliza os dados brutos e gera as bases da camada processed."""
    logger.info("=== [ETAPA 2] NORMALIZAÇÃO E LIMPEZA DE SCHEMA ===")
    selected = (
        AGENCIES.values()
        if agency_key == "all"
        else [AGENCIES[agency_key]]
        if agency_key in AGENCIES
        else []
    )

    if not selected:
        raise ValueError(f"Imobiliária '{agency_key}' inválida.")

    for agency in selected:
        normalizer = DataNormalizer(agency)
        normalizer.normalize()


def run_deduplication():
    """Identifica anúncios duplicados, analisa preços divergentes e gera a base canônica."""
    logger.info("=== [ETAPA 3] DESDUPLICAÇÃO E ANÁLISE DE MERCADO ===")
    dedup = PropertyDeduplicator()
    df_canonical, df_duplicates = dedup.consolidate()
    return df_canonical, df_duplicates


def run_clustering():
    """Segmenta a cidade em submercados espaciais via K-Means e salva a base analítica."""
    logger.info("=== [ETAPA 4] CLUSTERIZAÇÃO K-MEANS E SUBMERCADOS ===")
    clusterer = PropertyClusterer(n_clusters=4)
    df_clustered, model_artifact = clusterer.train_and_segment()
    return df_clustered, model_artifact


def run_training():
    """Treina e compara os modelos, selecionando e persistindo o melhor algoritmo."""
    logger.info("=== [ETAPA 5] TREINAMENTO E VALIDAÇÃO DE MODELOS ===")
    trainer = ModelTrainer()
    best_pipe, metrics = trainer.train_and_select_best()
    return best_pipe, metrics


def run_evaluation():
    """Calcula e exibe métricas detalhadas no conjunto de teste holdout."""
    logger.info("=== [ETAPA 6] AVALIAÇÃO DE PERFORMANCE PREDITIVA ===")
    evaluator = ModelEvaluator()
    metrics = evaluator.evaluate()
    return metrics


def run_full_pipeline(force_reload_extraction: bool = False):
    """Executa a esteira ponta a ponta: extração -> processamento -> desduplicação -> clusterização -> treino -> avaliação."""
    logger.info("INICIANDO EXECUÇÃO COMPLETA DO PIPELINE...")
    run_extraction(agency_key="all", force_reload=force_reload_extraction)
    run_processing(agency_key="all")
    run_deduplication()
    run_clustering()
    run_training()
    run_evaluation()
    logger.info("PIPELINE CONCLUÍDO COM SUCESSO!")

