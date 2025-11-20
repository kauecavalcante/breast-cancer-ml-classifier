"""
Breast Cancer ML Classifier Package

Este pacote contém módulos para carregar dados, preprocessar, treinar modelos,
avaliar performance e gerar visualizações para o projeto de classificação
de câncer de mama.
"""

__version__ = "1.0.0"
__author__ = "IEEE Project Team"

# Importações principais para facilitar o uso do pacote
from . import data_loader
from . import preprocessing
from . import models
from . import evaluation
from . import visualization

__all__ = [
    'data_loader',
    'preprocessing',
    'models',
    'evaluation',
    'visualization'
]
