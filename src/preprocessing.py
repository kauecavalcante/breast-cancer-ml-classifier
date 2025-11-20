"""
Preprocessing Module

Este módulo contém funções para preprocessamento dos dados,
incluindo divisão treino/teste, normalização e validação cruzada.
"""

from typing import Tuple, Any
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler


def split_data(X: np.ndarray, y: np.ndarray,
               test_size: float = 0.2,
               random_state: int = 42) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Divide os dados em conjuntos de treino e teste.

    Parameters
    ----------
    X : np.ndarray
        Features do dataset
    y : np.ndarray
        Target labels
    test_size : float, default=0.2
        Proporção do dataset para teste (0.0 a 1.0)
    random_state : int, default=42
        Seed para reprodutibilidade

    Returns
    -------
    X_train : np.ndarray
        Features de treino
    X_test : np.ndarray
        Features de teste
    y_train : np.ndarray
        Labels de treino
    y_test : np.ndarray
        Labels de teste

    Examples
    --------
    >>> X_train, X_test, y_train, y_test = split_data(X, y)
    >>> print(f"Treino: {X_train.shape}, Teste: {X_test.shape}")
    """
    print(f"\nDividindo dados em treino ({int((1-test_size)*100)}%) e teste ({int(test_size*100)}%)...")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=test_size,
        random_state=random_state,
        stratify=y  # Manter proporção das classes
    )

    print(f"✓ Divisão concluída!")
    print(f"  - Treino: {X_train.shape[0]} amostras")
    print(f"  - Teste: {X_test.shape[0]} amostras")

    # Verificar distribuição das classes
    unique_train, counts_train = np.unique(y_train, return_counts=True)
    unique_test, counts_test = np.unique(y_test, return_counts=True)

    print(f"\n  Distribuição - Treino: {dict(zip(unique_train, counts_train))}")
    print(f"  Distribuição - Teste: {dict(zip(unique_test, counts_test))}")

    return X_train, X_test, y_train, y_test


def scale_features(X_train: np.ndarray,
                   X_test: np.ndarray) -> Tuple[np.ndarray, np.ndarray, StandardScaler]:
    """
    Aplica StandardScaler para normalizar as features.

    IMPORTANTE: O scaler é ajustado apenas nos dados de treino e então
    aplicado aos dados de teste para evitar data leakage.

    Parameters
    ----------
    X_train : np.ndarray
        Features de treino
    X_test : np.ndarray
        Features de teste

    Returns
    -------
    X_train_scaled : np.ndarray
        Features de treino normalizadas
    X_test_scaled : np.ndarray
        Features de teste normalizadas
    scaler : StandardScaler
        Objeto scaler ajustado (para uso futuro)

    Examples
    --------
    >>> X_train_scaled, X_test_scaled, scaler = scale_features(X_train, X_test)
    """
    print("\nNormalizando features (StandardScaler)...")

    # Criar e ajustar scaler apenas nos dados de treino
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)

    # Aplicar transformação nos dados de teste
    X_test_scaled = scaler.transform(X_test)

    print("✓ Normalização concluída!")
    print(f"  - Média das features (treino): ~{X_train_scaled.mean():.4f}")
    print(f"  - Desvio padrão (treino): ~{X_train_scaled.std():.4f}")

    return X_train_scaled, X_test_scaled, scaler


def perform_cross_validation(model: Any,
                             X: np.ndarray,
                             y: np.ndarray,
                             cv: int = 5,
                             scoring: str = 'accuracy') -> Tuple[np.ndarray, float, float]:
    """
    Realiza validação cruzada estratificada.

    Parameters
    ----------
    model : estimator object
        Modelo do scikit-learn a ser avaliado
    X : np.ndarray
        Features de treino
    y : np.ndarray
        Labels de treino
    cv : int, default=5
        Número de folds para validação cruzada
    scoring : str, default='accuracy'
        Métrica para avaliação ('accuracy', 'f1', 'roc_auc', etc.)

    Returns
    -------
    scores : np.ndarray
        Array com o score de cada fold
    mean_score : float
        Média dos scores
    std_score : float
        Desvio padrão dos scores

    Examples
    --------
    >>> from sklearn.neighbors import KNeighborsClassifier
    >>> knn = KNeighborsClassifier(n_neighbors=5)
    >>> scores, mean, std = perform_cross_validation(knn, X_train, y_train)
    >>> print(f"Acurácia: {mean:.4f} ± {std:.4f}")
    """
    # Usar StratifiedKFold para manter proporção das classes
    skf = StratifiedKFold(n_splits=cv, shuffle=True, random_state=42)

    # Realizar validação cruzada
    scores = cross_val_score(model, X, y, cv=skf, scoring=scoring)

    mean_score = scores.mean()
    std_score = scores.std()

    return scores, mean_score, std_score


def get_feature_statistics(X_train: np.ndarray,
                           X_test: np.ndarray,
                           feature_names: list) -> dict:
    """
    Retorna estatísticas das features antes e depois da normalização.

    Parameters
    ----------
    X_train : np.ndarray
        Features de treino
    X_test : np.ndarray
        Features de teste
    feature_names : list
        Nomes das features

    Returns
    -------
    dict
        Dicionário com estatísticas das features
    """
    stats = {
        'train': {
            'mean': X_train.mean(axis=0),
            'std': X_train.std(axis=0),
            'min': X_train.min(axis=0),
            'max': X_train.max(axis=0)
        },
        'test': {
            'mean': X_test.mean(axis=0),
            'std': X_test.std(axis=0),
            'min': X_test.min(axis=0),
            'max': X_test.max(axis=0)
        },
        'feature_names': feature_names
    }

    return stats


def check_data_quality(X: np.ndarray, y: np.ndarray) -> dict:
    """
    Verifica a qualidade dos dados (valores faltantes, infinitos, etc.).

    Parameters
    ----------
    X : np.ndarray
        Features do dataset
    y : np.ndarray
        Target labels

    Returns
    -------
    dict
        Dicionário com informações sobre qualidade dos dados
    """
    quality_report = {
        'missing_values': np.isnan(X).sum(),
        'infinite_values': np.isinf(X).sum(),
        'negative_values': (X < 0).sum(),
        'zero_values': (X == 0).sum(),
        'duplicate_rows': len(X) - len(np.unique(X, axis=0)),
        'target_missing': np.isnan(y).sum(),
        'is_balanced': len(np.unique(y, return_counts=True)[1]) > 1
    }

    return quality_report


def print_preprocessing_summary(X_train: np.ndarray, X_test: np.ndarray,
                                y_train: np.ndarray, y_test: np.ndarray,
                                X_train_scaled: np.ndarray = None,
                                X_test_scaled: np.ndarray = None) -> None:
    """
    Imprime um resumo do preprocessamento realizado.

    Parameters
    ----------
    X_train, X_test : np.ndarray
        Dados originais de treino e teste
    y_train, y_test : np.ndarray
        Labels de treino e teste
    X_train_scaled, X_test_scaled : np.ndarray, optional
        Dados normalizados (se disponíveis)
    """
    print("\n" + "="*70)
    print("RESUMO DO PREPROCESSAMENTO")
    print("="*70)

    print(f"\nDados Originais:")
    print(f"  - Treino: {X_train.shape}")
    print(f"  - Teste: {X_test.shape}")

    if X_train_scaled is not None:
        print(f"\nDados Normalizados:")
        print(f"  - Treino: {X_train_scaled.shape}")
        print(f"  - Teste: {X_test_scaled.shape}")
        print(f"  - Média (treino normalizado): {X_train_scaled.mean():.4f}")
        print(f"  - Std (treino normalizado): {X_train_scaled.std():.4f}")

    print(f"\nDistribuição das Classes:")
    unique_train, counts_train = np.unique(y_train, return_counts=True)
    unique_test, counts_test = np.unique(y_test, return_counts=True)
    print(f"  - Treino: {dict(zip(unique_train, counts_train))}")
    print(f"  - Teste: {dict(zip(unique_test, counts_test))}")

    # Qualidade dos dados
    quality = check_data_quality(X_train, y_train)
    print(f"\nQualidade dos Dados:")
    print(f"  - Valores faltantes: {quality['missing_values']}")
    print(f"  - Valores infinitos: {quality['infinite_values']}")
    print(f"  - Linhas duplicadas: {quality['duplicate_rows']}")

    print("="*70 + "\n")


if __name__ == "__main__":
    # Teste do módulo
    from data_loader import load_breast_cancer_data

    # Carregar dados
    X, y, feature_names, target_names = load_breast_cancer_data()

    # Verificar qualidade
    quality = check_data_quality(X, y)
    print("\nQualidade dos dados:", quality)

    # Dividir dados
    X_train, X_test, y_train, y_test = split_data(X, y)

    # Normalizar
    X_train_scaled, X_test_scaled, scaler = scale_features(X_train, X_test)

    # Resumo
    print_preprocessing_summary(X_train, X_test, y_train, y_test,
                                X_train_scaled, X_test_scaled)
