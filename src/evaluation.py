"""
Evaluation Module

Este módulo contém funções para avaliar os modelos de Machine Learning
calculando métricas de performance como acurácia, precisão, recall, F1-score,
AUC-ROC, matriz de confusão, etc.
"""

from typing import Dict, Any, Tuple
import time
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report,
    roc_curve
)


def evaluate_model(model: Any,
                   X_test: np.ndarray,
                   y_test: np.ndarray,
                   model_name: str = "Model") -> Dict[str, Any]:
    """
    Avalia um modelo calculando todas as métricas de performance.

    Parameters
    ----------
    model : estimator
        Modelo treinado do scikit-learn
    X_test : np.ndarray
        Features de teste
    y_test : np.ndarray
        Labels de teste (ground truth)
    model_name : str, default="Model"
        Nome do modelo para identificação

    Returns
    -------
    dict
        Dicionário contendo todas as métricas:
        - accuracy: Acurácia
        - precision: Precisão
        - recall: Recall/Sensibilidade
        - f1_score: F1-Score
        - specificity: Especificidade
        - auc_roc: AUC-ROC
        - confusion_matrix: Matriz de confusão
        - prediction_time: Tempo de predição

    Examples
    --------
    >>> metrics = evaluate_model(knn_model, X_test, y_test, "KNN")
    >>> print(f"Acurácia: {metrics['accuracy']:.4f}")
    """
    print(f"\nAvaliando modelo: {model_name}")

    # Medir tempo de predição
    start_time = time.time()
    y_pred = model.predict(X_test)
    prediction_time = time.time() - start_time

    # Calcular probabilidades (para AUC-ROC)
    if hasattr(model, 'predict_proba'):
        y_proba = model.predict_proba(X_test)[:, 1]
    else:
        # Para modelos sem predict_proba (ex: SVM sem probability=True)
        y_proba = model.decision_function(X_test)

    # Calcular métricas principais
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, average='binary')
    recall = recall_score(y_test, y_pred, average='binary')
    f1 = f1_score(y_test, y_pred, average='binary')
    auc_roc = roc_auc_score(y_test, y_proba)

    # Matriz de confusão
    cm = confusion_matrix(y_test, y_pred)

    # Calcular especificidade manualmente
    tn, fp, fn, tp = cm.ravel()
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0

    # Preparar resultados
    metrics = {
        'model_name': model_name,
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1_score': f1,
        'specificity': specificity,
        'auc_roc': auc_roc,
        'confusion_matrix': cm.tolist(),
        'cm_components': {
            'TP': int(tp),
            'TN': int(tn),
            'FP': int(fp),
            'FN': int(fn)
        },
        'prediction_time': prediction_time,
        'n_test_samples': len(y_test),
        'y_pred': y_pred.tolist(),
        'y_proba': y_proba.tolist()
    }

    # Imprimir resumo
    print(f"  ✓ Acurácia: {accuracy:.4f}")
    print(f"  ✓ Precisão: {precision:.4f}")
    print(f"  ✓ Recall: {recall:.4f}")
    print(f"  ✓ F1-Score: {f1:.4f}")
    print(f"  ✓ AUC-ROC: {auc_roc:.4f}")
    print(f"  ✓ Tempo de predição: {prediction_time:.4f}s")

    return metrics


def get_confusion_matrix(model: Any,
                        X_test: np.ndarray,
                        y_test: np.ndarray) -> np.ndarray:
    """
    Retorna a matriz de confusão.

    Parameters
    ----------
    model : estimator
        Modelo treinado
    X_test : np.ndarray
        Features de teste
    y_test : np.ndarray
        Labels de teste

    Returns
    -------
    np.ndarray
        Matriz de confusão 2x2

    Examples
    --------
    >>> cm = get_confusion_matrix(model, X_test, y_test)
    >>> print(cm)
    [[TN FP]
     [FN TP]]
    """
    y_pred = model.predict(X_test)
    cm = confusion_matrix(y_test, y_pred)
    return cm


def get_classification_report(model: Any,
                              X_test: np.ndarray,
                              y_test: np.ndarray,
                              target_names: list) -> str:
    """
    Retorna o relatório de classificação completo.

    Parameters
    ----------
    model : estimator
        Modelo treinado
    X_test : np.ndarray
        Features de teste
    y_test : np.ndarray
        Labels de teste
    target_names : list
        Nomes das classes

    Returns
    -------
    str
        Relatório de classificação formatado

    Examples
    --------
    >>> report = get_classification_report(model, X_test, y_test, target_names)
    >>> print(report)
    """
    y_pred = model.predict(X_test)
    report = classification_report(y_test, y_pred, target_names=target_names)
    return report


def get_roc_curve_data(model: Any,
                       X_test: np.ndarray,
                       y_test: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Retorna os dados para plotar a curva ROC.

    Parameters
    ----------
    model : estimator
        Modelo treinado
    X_test : np.ndarray
        Features de teste
    y_test : np.ndarray
        Labels de teste

    Returns
    -------
    fpr : np.ndarray
        False Positive Rate
    tpr : np.ndarray
        True Positive Rate
    thresholds : np.ndarray
        Thresholds

    Examples
    --------
    >>> fpr, tpr, thresholds = get_roc_curve_data(model, X_test, y_test)
    """
    if hasattr(model, 'predict_proba'):
        y_proba = model.predict_proba(X_test)[:, 1]
    else:
        y_proba = model.decision_function(X_test)

    fpr, tpr, thresholds = roc_curve(y_test, y_proba)
    return fpr, tpr, thresholds


def compare_models(models_metrics: Dict[str, Dict]) -> pd.DataFrame:
    """
    Compara múltiplos modelos e retorna DataFrame comparativo.

    Parameters
    ----------
    models_metrics : dict
        Dicionário com métricas de cada modelo
        Formato: {'KNN': metrics_dict, 'SVM': metrics_dict, ...}

    Returns
    -------
    pd.DataFrame
        DataFrame comparativo com todas as métricas

    Examples
    --------
    >>> metrics_dict = {'KNN': knn_metrics, 'SVM': svm_metrics}
    >>> df = compare_models(metrics_dict)
    >>> print(df)
    """
    comparison_data = []

    for model_name, metrics in models_metrics.items():
        row = {
            'Model': model_name,
            'Accuracy': metrics['accuracy'],
            'Precision': metrics['precision'],
            'Recall': metrics['recall'],
            'F1-Score': metrics['f1_score'],
            'Specificity': metrics['specificity'],
            'AUC-ROC': metrics['auc_roc'],
            'Training_Time': metrics.get('training_time', 0),
            'Prediction_Time': metrics['prediction_time']
        }
        comparison_data.append(row)

    df = pd.DataFrame(comparison_data)

    # Ordenar por AUC-ROC (decrescente)
    df = df.sort_values('AUC-ROC', ascending=False).reset_index(drop=True)

    return df


def print_detailed_metrics(metrics: Dict[str, Any]) -> None:
    """
    Imprime métricas detalhadas de um modelo.

    Parameters
    ----------
    metrics : dict
        Dicionário com métricas do modelo
    """
    print("\n" + "="*70)
    print(f"MÉTRICAS DETALHADAS - {metrics['model_name'].upper()}")
    print("="*70)

    print("\nMétricas de Performance:")
    print(f"  - Acurácia: {metrics['accuracy']:.4f}")
    print(f"  - Precisão: {metrics['precision']:.4f}")
    print(f"  - Recall (Sensibilidade): {metrics['recall']:.4f}")
    print(f"  - F1-Score: {metrics['f1_score']:.4f}")
    print(f"  - Especificidade: {metrics['specificity']:.4f}")
    print(f"  - AUC-ROC: {metrics['auc_roc']:.4f}")

    print("\nMatriz de Confusão:")
    cm = metrics['cm_components']
    print(f"  - True Positives (TP): {cm['TP']}")
    print(f"  - True Negatives (TN): {cm['TN']}")
    print(f"  - False Positives (FP): {cm['FP']}")
    print(f"  - False Negatives (FN): {cm['FN']}")

    print("\nDesempenho:")
    print(f"  - Tempo de predição: {metrics['prediction_time']:.4f}s")
    print(f"  - Amostras de teste: {metrics['n_test_samples']}")

    print("="*70 + "\n")


def print_comparison_table(df_comparison: pd.DataFrame) -> None:
    """
    Imprime tabela de comparação formatada.

    Parameters
    ----------
    df_comparison : pd.DataFrame
        DataFrame com comparação dos modelos
    """
    print("\n" + "="*70)
    print("COMPARAÇÃO DE MODELOS")
    print("="*70)

    # Configurar formatação
    pd.set_option('display.max_columns', None)
    pd.set_option('display.width', None)
    pd.set_option('display.precision', 4)

    print("\n", df_comparison.to_string(index=False), "\n")

    # Destacar melhor modelo em cada métrica
    print("\nMelhores resultados:")
    metrics_cols = ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'AUC-ROC']

    for metric in metrics_cols:
        best_idx = df_comparison[metric].idxmax()
        best_model = df_comparison.loc[best_idx, 'Model']
        best_value = df_comparison.loc[best_idx, metric]
        print(f"  - {metric}: {best_model} ({best_value:.4f})")

    print("="*70 + "\n")


def calculate_additional_metrics(y_test: np.ndarray,
                                 y_pred: np.ndarray) -> Dict[str, float]:
    """
    Calcula métricas adicionais úteis para análise.

    Parameters
    ----------
    y_test : np.ndarray
        Labels verdadeiros
    y_pred : np.ndarray
        Labels preditos

    Returns
    -------
    dict
        Métricas adicionais (NPV, PPV, etc.)
    """
    cm = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = cm.ravel()

    # Positive Predictive Value (mesma que precisão)
    ppv = tp / (tp + fp) if (tp + fp) > 0 else 0

    # Negative Predictive Value
    npv = tn / (tn + fn) if (tn + fn) > 0 else 0

    # False Positive Rate
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0

    # False Negative Rate
    fnr = fn / (fn + tp) if (fn + tp) > 0 else 0

    # Matthews Correlation Coefficient
    mcc_numerator = (tp * tn) - (fp * fn)
    mcc_denominator = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = mcc_numerator / mcc_denominator if mcc_denominator > 0 else 0

    additional_metrics = {
        'PPV': ppv,
        'NPV': npv,
        'FPR': fpr,
        'FNR': fnr,
        'MCC': mcc
    }

    return additional_metrics


if __name__ == "__main__":
    # Teste do módulo
    from data_loader import load_breast_cancer_data
    from preprocessing import split_data, scale_features
    from models import train_knn

    # Preparar dados
    X, y, feature_names, target_names = load_breast_cancer_data()
    X_train, X_test, y_train, y_test = split_data(X, y)
    X_train_scaled, X_test_scaled, scaler = scale_features(X_train, X_test)

    # Treinar modelo de teste
    knn_model, knn_train_results = train_knn(X_train_scaled, y_train, k_values=[5])

    # Avaliar
    knn_metrics = evaluate_model(knn_model, X_test_scaled, y_test, "KNN")
    knn_metrics['training_time'] = knn_train_results['training_time']

    # Imprimir métricas
    print_detailed_metrics(knn_metrics)

    # Relatório de classificação
    print("\nRelatório de Classificação:")
    report = get_classification_report(knn_model, X_test_scaled, y_test, target_names)
    print(report)
