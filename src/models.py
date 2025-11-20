"""
Models Module

Este módulo contém funções para treinar e otimizar os modelos de Machine Learning:
- K-Nearest Neighbors (KNN)
- Support Vector Machine (SVM)
- Random Forest
"""

from typing import Tuple, Dict, Any
import time
import numpy as np
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, StratifiedKFold
import joblib


def train_knn(X_train: np.ndarray,
              y_train: np.ndarray,
              k_values: list = [3, 5, 7, 9, 11],
              cv: int = 5) -> Tuple[KNeighborsClassifier, Dict[str, Any]]:
    """
    Treina modelo K-Nearest Neighbors com otimização de hiperparâmetros.

    Parameters
    ----------
    X_train : np.ndarray
        Features de treino (normalizadas)
    y_train : np.ndarray
        Labels de treino
    k_values : list, default=[3, 5, 7, 9, 11]
        Lista de valores de k para testar
    cv : int, default=5
        Número de folds para validação cruzada

    Returns
    -------
    best_model : KNeighborsClassifier
        Melhor modelo KNN treinado
    results : dict
        Dicionário com resultados do treinamento (parâmetros, scores, tempo)

    Examples
    --------
    >>> knn_model, knn_results = train_knn(X_train_scaled, y_train)
    >>> print(f"Melhor k: {knn_results['best_params']}")
    """
    print("\n" + "="*70)
    print("TREINANDO KNN (K-Nearest Neighbors)")
    print("="*70)

    # Registrar tempo de início
    start_time = time.time()

    # Definir grid de parâmetros
    param_grid = {
        'n_neighbors': k_values,
        'weights': ['uniform', 'distance'],
        'metric': ['euclidean', 'manhattan']
    }

    # Criar modelo base
    knn = KNeighborsClassifier()

    # Grid Search com validação cruzada estratificada
    skf = StratifiedKFold(n_splits=cv, shuffle=True, random_state=42)

    grid_search = GridSearchCV(
        estimator=knn,
        param_grid=param_grid,
        cv=skf,
        scoring='accuracy',
        n_jobs=-1,
        verbose=1
    )

    print(f"\nIniciando Grid Search...")
    print(f"  - Testando {len(k_values)} valores de k: {k_values}")
    print(f"  - Validação cruzada: {cv}-fold estratificada")
    print(f"  - Total de combinações: {len(k_values) * 2 * 2}")

    # Treinar
    grid_search.fit(X_train, y_train)

    # Calcular tempo de treinamento
    training_time = time.time() - start_time

    # Melhor modelo
    best_model = grid_search.best_estimator_

    print(f"\n✓ Treinamento concluído!")
    print(f"  - Melhor k: {grid_search.best_params_['n_neighbors']}")
    print(f"  - Melhor weight: {grid_search.best_params_['weights']}")
    print(f"  - Melhor métrica: {grid_search.best_params_['metric']}")
    print(f"  - Melhor score (CV): {grid_search.best_score_:.4f}")
    print(f"  - Tempo de treinamento: {training_time:.2f}s")

    # Preparar resultados
    results = {
        'model_name': 'KNN',
        'best_params': grid_search.best_params_,
        'best_score': grid_search.best_score_,
        'cv_results': grid_search.cv_results_,
        'training_time': training_time,
        'all_scores': grid_search.cv_results_['mean_test_score'],
        'grid_search': grid_search
    }

    print("="*70 + "\n")

    return best_model, results


def train_svm(X_train: np.ndarray,
              y_train: np.ndarray,
              C_values: list = [0.1, 1, 10, 100],
              gamma_values: list = ['scale', 'auto', 0.001, 0.01],
              cv: int = 5) -> Tuple[SVC, Dict[str, Any]]:
    """
    Treina modelo Support Vector Machine com kernel RBF.

    Parameters
    ----------
    X_train : np.ndarray
        Features de treino (normalizadas)
    y_train : np.ndarray
        Labels de treino
    C_values : list, default=[0.1, 1, 10, 100]
        Lista de valores de C (regularização) para testar
    gamma_values : list, default=['scale', 'auto', 0.001, 0.01]
        Lista de valores de gamma para testar
    cv : int, default=5
        Número de folds para validação cruzada

    Returns
    -------
    best_model : SVC
        Melhor modelo SVM treinado
    results : dict
        Dicionário com resultados do treinamento

    Examples
    --------
    >>> svm_model, svm_results = train_svm(X_train_scaled, y_train)
    """
    print("\n" + "="*70)
    print("TREINANDO SVM (Support Vector Machine) - Kernel RBF")
    print("="*70)

    start_time = time.time()

    # Definir grid de parâmetros
    param_grid = {
        'C': C_values,
        'gamma': gamma_values,
        'kernel': ['rbf']
    }

    # Criar modelo base
    svm = SVC(probability=True, random_state=42)

    # Grid Search
    skf = StratifiedKFold(n_splits=cv, shuffle=True, random_state=42)

    grid_search = GridSearchCV(
        estimator=svm,
        param_grid=param_grid,
        cv=skf,
        scoring='accuracy',
        n_jobs=-1,
        verbose=1
    )

    print(f"\nIniciando Grid Search...")
    print(f"  - Testando C: {C_values}")
    print(f"  - Testando gamma: {gamma_values}")
    print(f"  - Validação cruzada: {cv}-fold estratificada")
    print(f"  - Total de combinações: {len(C_values) * len(gamma_values)}")

    # Treinar
    grid_search.fit(X_train, y_train)

    training_time = time.time() - start_time
    best_model = grid_search.best_estimator_

    print(f"\n✓ Treinamento concluído!")
    print(f"  - Melhor C: {grid_search.best_params_['C']}")
    print(f"  - Melhor gamma: {grid_search.best_params_['gamma']}")
    print(f"  - Melhor score (CV): {grid_search.best_score_:.4f}")
    print(f"  - Tempo de treinamento: {training_time:.2f}s")

    results = {
        'model_name': 'SVM',
        'best_params': grid_search.best_params_,
        'best_score': grid_search.best_score_,
        'cv_results': grid_search.cv_results_,
        'training_time': training_time,
        'all_scores': grid_search.cv_results_['mean_test_score'],
        'grid_search': grid_search
    }

    print("="*70 + "\n")

    return best_model, results


def train_random_forest(X_train: np.ndarray,
                        y_train: np.ndarray,
                        n_estimators_values: list = [50, 100, 200],
                        max_depth_values: list = [None, 10, 20, 30],
                        cv: int = 5) -> Tuple[RandomForestClassifier, Dict[str, Any]]:
    """
    Treina modelo Random Forest com otimização de hiperparâmetros.

    Parameters
    ----------
    X_train : np.ndarray
        Features de treino
    y_train : np.ndarray
        Labels de treino
    n_estimators_values : list, default=[50, 100, 200]
        Lista de números de árvores para testar
    max_depth_values : list, default=[None, 10, 20, 30]
        Lista de profundidades máximas para testar
    cv : int, default=5
        Número de folds para validação cruzada

    Returns
    -------
    best_model : RandomForestClassifier
        Melhor modelo Random Forest treinado
    results : dict
        Dicionário com resultados, incluindo feature importance

    Examples
    --------
    >>> rf_model, rf_results = train_random_forest(X_train, y_train)
    >>> print(f"Feature importance: {rf_results['feature_importance']}")
    """
    print("\n" + "="*70)
    print("TREINANDO RANDOM FOREST")
    print("="*70)

    start_time = time.time()

    # Definir grid de parâmetros
    param_grid = {
        'n_estimators': n_estimators_values,
        'max_depth': max_depth_values,
        'min_samples_split': [2, 5, 10],
        'min_samples_leaf': [1, 2, 4],
        'max_features': ['sqrt', 'log2']
    }

    # Criar modelo base
    rf = RandomForestClassifier(random_state=42, n_jobs=-1)

    # Grid Search
    skf = StratifiedKFold(n_splits=cv, shuffle=True, random_state=42)

    grid_search = GridSearchCV(
        estimator=rf,
        param_grid=param_grid,
        cv=skf,
        scoring='accuracy',
        n_jobs=-1,
        verbose=1
    )

    print(f"\nIniciando Grid Search...")
    print(f"  - Testando n_estimators: {n_estimators_values}")
    print(f"  - Testando max_depth: {max_depth_values}")
    print(f"  - Validação cruzada: {cv}-fold estratificada")
    total_combinations = (len(n_estimators_values) * len(max_depth_values) *
                         3 * 3 * 2)  # 3 min_samples_split, 3 min_samples_leaf, 2 max_features
    print(f"  - Total de combinações: {total_combinations}")

    # Treinar
    grid_search.fit(X_train, y_train)

    training_time = time.time() - start_time
    best_model = grid_search.best_estimator_

    # Obter importância das features
    feature_importance = best_model.feature_importances_

    print(f"\n✓ Treinamento concluído!")
    print(f"  - Melhor n_estimators: {grid_search.best_params_['n_estimators']}")
    print(f"  - Melhor max_depth: {grid_search.best_params_['max_depth']}")
    print(f"  - Melhor min_samples_split: {grid_search.best_params_['min_samples_split']}")
    print(f"  - Melhor score (CV): {grid_search.best_score_:.4f}")
    print(f"  - Tempo de treinamento: {training_time:.2f}s")

    results = {
        'model_name': 'Random_Forest',
        'best_params': grid_search.best_params_,
        'best_score': grid_search.best_score_,
        'cv_results': grid_search.cv_results_,
        'training_time': training_time,
        'all_scores': grid_search.cv_results_['mean_test_score'],
        'feature_importance': feature_importance,
        'grid_search': grid_search
    }

    print("="*70 + "\n")

    return best_model, results


def save_model(model: Any, filepath: str) -> None:
    """
    Salva modelo treinado usando joblib.

    Parameters
    ----------
    model : estimator
        Modelo treinado do scikit-learn
    filepath : str
        Caminho completo para salvar o modelo (incluindo .pkl)

    Examples
    --------
    >>> save_model(knn_model, 'results/models/knn_model.pkl')
    """
    joblib.dump(model, filepath)
    print(f"✓ Modelo salvo em: {filepath}")


def load_model(filepath: str) -> Any:
    """
    Carrega modelo salvo.

    Parameters
    ----------
    filepath : str
        Caminho do arquivo .pkl do modelo

    Returns
    -------
    model : estimator
        Modelo carregado

    Examples
    --------
    >>> model = load_model('results/models/knn_model.pkl')
    """
    model = joblib.load(filepath)
    print(f"✓ Modelo carregado de: {filepath}")
    return model


def get_model_params(model: Any) -> dict:
    """
    Retorna os parâmetros do modelo treinado.

    Parameters
    ----------
    model : estimator
        Modelo do scikit-learn

    Returns
    -------
    dict
        Dicionário com os parâmetros do modelo
    """
    return model.get_params()


def print_models_summary(knn_results: dict = None,
                        svm_results: dict = None,
                        rf_results: dict = None) -> None:
    """
    Imprime resumo comparativo dos modelos treinados.

    Parameters
    ----------
    knn_results : dict, optional
        Resultados do KNN
    svm_results : dict, optional
        Resultados do SVM
    rf_results : dict, optional
        Resultados do Random Forest
    """
    print("\n" + "="*70)
    print("RESUMO DO TREINAMENTO DOS MODELOS")
    print("="*70)

    results_list = [
        ('KNN', knn_results),
        ('SVM', svm_results),
        ('Random Forest', rf_results)
    ]

    for name, results in results_list:
        if results is not None:
            print(f"\n{name}:")
            print(f"  - Melhor score (CV): {results['best_score']:.4f}")
            print(f"  - Tempo de treinamento: {results['training_time']:.2f}s")
            print(f"  - Melhores parâmetros: {results['best_params']}")

    print("\n" + "="*70 + "\n")


if __name__ == "__main__":
    # Teste do módulo
    from data_loader import load_breast_cancer_data
    from preprocessing import split_data, scale_features

    # Carregar e preparar dados
    X, y, feature_names, target_names = load_breast_cancer_data()
    X_train, X_test, y_train, y_test = split_data(X, y)
    X_train_scaled, X_test_scaled, scaler = scale_features(X_train, X_test)

    # Treinar modelos (teste rápido com menos parâmetros)
    print("\n### TESTE DO MÓDULO - Configuração rápida ###\n")

    knn_model, knn_results = train_knn(X_train_scaled, y_train, k_values=[3, 5, 7])
    print_models_summary(knn_results=knn_results)
