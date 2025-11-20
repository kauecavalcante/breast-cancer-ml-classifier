"""
Data Loader Module

Este módulo é responsável por carregar o dataset Breast Cancer Wisconsin
do scikit-learn e fornecer informações sobre os dados.
"""

from typing import Tuple, Dict, Any
import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer


def load_breast_cancer_data() -> Tuple[np.ndarray, np.ndarray, list, list]:
    """
    Carrega o dataset Breast Cancer Wisconsin do scikit-learn.

    Returns
    -------
    X : np.ndarray
        Features do dataset (569 amostras x 30 features)
    y : np.ndarray
        Target labels (0 = maligno, 1 = benigno)
    feature_names : list
        Lista com os nomes das 30 features
    target_names : list
        Lista com os nomes das classes ['malignant', 'benign']

    Examples
    --------
    >>> X, y, feature_names, target_names = load_breast_cancer_data()
    >>> print(f"Shape dos dados: {X.shape}")
    Shape dos dados: (569, 30)
    """
    print("Carregando dataset Breast Cancer Wisconsin...")

    # Carregar dataset do scikit-learn
    data = load_breast_cancer()

    X = data.data
    y = data.target
    feature_names = list(data.feature_names)
    target_names = list(data.target_names)

    print(f"✓ Dataset carregado com sucesso!")
    print(f"  - Total de amostras: {X.shape[0]}")
    print(f"  - Total de features: {X.shape[1]}")
    print(f"  - Classes: {target_names}")

    return X, y, feature_names, target_names


def get_data_info(X: np.ndarray, y: np.ndarray,
                  feature_names: list, target_names: list) -> Dict[str, Any]:
    """
    Retorna informações detalhadas sobre o dataset.

    Parameters
    ----------
    X : np.ndarray
        Features do dataset
    y : np.ndarray
        Target labels
    feature_names : list
        Nomes das features
    target_names : list
        Nomes das classes

    Returns
    -------
    dict
        Dicionário contendo informações sobre o dataset:
        - n_samples: número de amostras
        - n_features: número de features
        - n_classes: número de classes
        - class_names: nomes das classes
        - class_distribution: distribuição das classes
        - feature_names: nomes das features

    Examples
    --------
    >>> info = get_data_info(X, y, feature_names, target_names)
    >>> print(f"Amostras: {info['n_samples']}")
    """
    # Contagem de cada classe
    unique, counts = np.unique(y, return_counts=True)
    class_distribution = dict(zip([target_names[i] for i in unique], counts))

    info = {
        'n_samples': X.shape[0],
        'n_features': X.shape[1],
        'n_classes': len(np.unique(y)),
        'class_names': target_names,
        'class_distribution': class_distribution,
        'feature_names': feature_names,
        'feature_ranges': {
            'min': X.min(axis=0),
            'max': X.max(axis=0),
            'mean': X.mean(axis=0),
            'std': X.std(axis=0)
        }
    }

    return info


def create_dataframe(X: np.ndarray, y: np.ndarray,
                     feature_names: list) -> pd.DataFrame:
    """
    Cria um DataFrame pandas com os dados e labels.

    Parameters
    ----------
    X : np.ndarray
        Features do dataset
    y : np.ndarray
        Target labels
    feature_names : list
        Nomes das features

    Returns
    -------
    pd.DataFrame
        DataFrame contendo todas as features e a coluna 'target'

    Examples
    --------
    >>> df = create_dataframe(X, y, feature_names)
    >>> print(df.head())
    """
    # Criar DataFrame com features
    df = pd.DataFrame(X, columns=feature_names)

    # Adicionar coluna target
    df['target'] = y

    return df


def get_data_statistics(X: np.ndarray, feature_names: list) -> pd.DataFrame:
    """
    Retorna estatísticas descritivas das features.

    Parameters
    ----------
    X : np.ndarray
        Features do dataset
    feature_names : list
        Nomes das features

    Returns
    -------
    pd.DataFrame
        DataFrame com estatísticas descritivas (mean, std, min, max, etc.)

    Examples
    --------
    >>> stats = get_data_statistics(X, feature_names)
    >>> print(stats)
    """
    df = pd.DataFrame(X, columns=feature_names)
    stats = df.describe()

    return stats


def print_data_summary(X: np.ndarray, y: np.ndarray,
                       feature_names: list, target_names: list) -> None:
    """
    Imprime um resumo completo dos dados.

    Parameters
    ----------
    X : np.ndarray
        Features do dataset
    y : np.ndarray
        Target labels
    feature_names : list
        Nomes das features
    target_names : list
        Nomes das classes
    """
    print("\n" + "="*70)
    print("RESUMO DO DATASET - BREAST CANCER WISCONSIN")
    print("="*70)

    info = get_data_info(X, y, feature_names, target_names)

    print(f"\nDimensões:")
    print(f"  - Número de amostras: {info['n_samples']}")
    print(f"  - Número de features: {info['n_features']}")
    print(f"  - Número de classes: {info['n_classes']}")

    print(f"\nClasses:")
    for class_name, count in info['class_distribution'].items():
        percentage = (count / info['n_samples']) * 100
        print(f"  - {class_name}: {count} amostras ({percentage:.2f}%)")

    print(f"\nPrimeiras 5 features:")
    for i, name in enumerate(feature_names[:5]):
        print(f"  {i+1}. {name}")
    print(f"  ... (total de {len(feature_names)} features)")

    print("="*70 + "\n")


if __name__ == "__main__":
    # Teste do módulo
    X, y, feature_names, target_names = load_breast_cancer_data()
    print_data_summary(X, y, feature_names, target_names)

    # Criar DataFrame
    df = create_dataframe(X, y, feature_names)
    print("\nDataFrame criado:")
    print(df.head())

    # Estatísticas
    print("\nEstatísticas descritivas:")
    stats = get_data_statistics(X, feature_names)
    print(stats.iloc[:, :3])  # Mostrar apenas primeiras 3 colunas
