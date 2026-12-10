"""Multilingual intelligence modules: language detection, translation, and cross-lingual analysis."""

from .language_detector import LanguageDetector
from .translator import NewsTranslator
from .cross_lingual_analyzer import CrossLingualAnalyzer

__all__ = ["LanguageDetector", "NewsTranslator", "CrossLingualAnalyzer"]
