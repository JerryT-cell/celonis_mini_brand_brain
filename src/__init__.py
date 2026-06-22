"""Celonis Mini Brand Brain — a governed, citation-backed RAG assistant."""

from src.brain import BrandBrain
from src.config import Settings, get_settings

__all__ = ["BrandBrain", "Settings", "get_settings"]

__version__ = "1.0.0"
