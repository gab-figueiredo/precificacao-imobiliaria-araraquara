"""Módulo de processamento, normalização de schema e desduplicação."""

from src.processing.normalizer import DataNormalizer
from src.processing.deduplication import PropertyDeduplicator

__all__ = ["DataNormalizer", "PropertyDeduplicator"]
