"""
Visualization Module

Este módulo contém funções para gerar todas as visualizações do projeto:
- Matrizes de confusão
- Curvas ROC
- Gráficos de comparação de modelos
- Importância de features
- Curvas de aprendizado
"""

from typing import Dict, Any, List
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import learning_curve
from sklearn.metrics import roc_curve, auc

# Configurações globais de estilo
sns.set_style("whitegrid")
plt.rcParams['figure.dpi'] = 300
plt.rcParams['savefig.dpi'] = 300
plt.rcParams['font.size'] = 10
plt.rcParams['axes.labelsize'] = 11
plt.rcParams['axes.titlesize'] = 12
plt.rcParams['xtick.labelsize'] = 9
plt.rcParams['ytick.labelsize'] = 9
plt.rcParams['legend.fontsize'] = 9


def ensure_dir(directory: str) -> None:
    """
    Garante que o diretório existe, criando-o se necessário.

    Parameters
    ----------
    directory : str
        Caminho do diretório
    """
    if not os.path.exists(directory):
        os.makedirs(directory)
        print(f"✓ Diretório criado: {directory}")


def plot_confusion_matrix(cm: np.ndarray,
                          model_name: str,
                          target_names: List[str],
                          save_path: str) -> None:
    """
    Plota e salva a matriz de confusão.

    Parameters
    ----------
    cm : np.ndarray
        Matriz de confusão 2x2
    model_name : str
        Nome do modelo
    target_names : list
        Nomes das classes
    save_path : str
        Caminho completo para salvar a figura

    Examples
    --------
    >>> plot_confusion_matrix(cm, "KNN", target_names,
    ...                       "results/plots/confusion_matrices/knn_cm.png")
    """
    ensure_dir(os.path.dirname(save_path))

    # Criar figura
    fig, ax = plt.subplots(figsize=(8, 6))

    # Criar heatmap
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=target_names,
                yticklabels=target_names,
                cbar_kws={'label': 'Count'},
                ax=ax)

    # Títulos e labels
    ax.set_title(f'Confusion Matrix - {model_name}', fontsize=14, fontweight='bold')
    ax.set_ylabel('True Label', fontsize=12)
    ax.set_xlabel('Predicted Label', fontsize=12)

    # Adicionar percentagens
    total = np.sum(cm)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            percentage = (cm[i, j] / total) * 100
            ax.text(j + 0.5, i + 0.7, f'({percentage:.1f}%)',
                   ha='center', va='center', fontsize=9, color='gray')

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"✓ Matriz de confusão salva: {save_path}")


def plot_roc_curves(models_dict: Dict[str, Any],
                   X_test: np.ndarray,
                   y_test: np.ndarray,
                   save_path: str) -> None:
    """
    Plota curvas ROC de múltiplos modelos em um único gráfico.

    Parameters
    ----------
    models_dict : dict
        Dicionário com modelos treinados
        Formato: {'KNN': model, 'SVM': model, ...}
    X_test : np.ndarray
        Features de teste
    y_test : np.ndarray
        Labels de teste
    save_path : str
        Caminho para salvar a figura

    Examples
    --------
    >>> models = {'KNN': knn_model, 'SVM': svm_model, 'RF': rf_model}
    >>> plot_roc_curves(models, X_test, y_test, "results/plots/roc_curves.png")
    """
    ensure_dir(os.path.dirname(save_path))

    # Criar figura
    fig, ax = plt.subplots(figsize=(10, 8))

    # Cores para cada modelo
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']

    # Plotar curva ROC para cada modelo
    for idx, (model_name, model) in enumerate(models_dict.items()):
        # Obter probabilidades
        if hasattr(model, 'predict_proba'):
            y_proba = model.predict_proba(X_test)[:, 1]
        else:
            y_proba = model.decision_function(X_test)

        # Calcular FPR, TPR e AUC
        fpr, tpr, _ = roc_curve(y_test, y_proba)
        roc_auc = auc(fpr, tpr)

        # Plotar
        ax.plot(fpr, tpr, color=colors[idx % len(colors)],
               lw=2, label=f'{model_name} (AUC = {roc_auc:.4f})')

    # Linha diagonal (random classifier)
    ax.plot([0, 1], [0, 1], 'k--', lw=2, label='Random Classifier (AUC = 0.5000)')

    # Configurações do gráfico
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel('False Positive Rate', fontsize=12)
    ax.set_ylabel('True Positive Rate', fontsize=12)
    ax.set_title('ROC Curves - Model Comparison', fontsize=14, fontweight='bold')
    ax.legend(loc='lower right', fontsize=10)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"✓ Curvas ROC salvas: {save_path}")


def plot_feature_importance(importances: np.ndarray,
                           feature_names: List[str],
                           save_path: str,
                           top_n: int = 20) -> None:
    """
    Plota as top N features mais importantes (Random Forest).

    Parameters
    ----------
    importances : np.ndarray
        Array com importâncias das features
    feature_names : list
        Nomes das features
    save_path : str
        Caminho para salvar a figura
    top_n : int, default=20
        Número de top features para mostrar

    Examples
    --------
    >>> plot_feature_importance(rf_model.feature_importances_, feature_names,
    ...                          "results/plots/feature_importance.png")
    """
    ensure_dir(os.path.dirname(save_path))

    # Criar DataFrame e ordenar
    df = pd.DataFrame({
        'feature': feature_names,
        'importance': importances
    })
    df = df.sort_values('importance', ascending=False).head(top_n)

    # Criar figura
    fig, ax = plt.subplots(figsize=(10, 8))

    # Criar barplot horizontal
    colors = plt.cm.viridis(np.linspace(0.3, 0.9, len(df)))
    bars = ax.barh(range(len(df)), df['importance'], color=colors)

    # Configurações
    ax.set_yticks(range(len(df)))
    ax.set_yticklabels(df['feature'])
    ax.set_xlabel('Importance', fontsize=12)
    ax.set_ylabel('Features', fontsize=12)
    ax.set_title(f'Top {top_n} Most Important Features - Random Forest',
                fontsize=14, fontweight='bold')
    ax.invert_yaxis()

    # Adicionar valores nas barras
    for i, (bar, value) in enumerate(zip(bars, df['importance'])):
        ax.text(value + 0.001, i, f'{value:.4f}',
               va='center', fontsize=8)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"✓ Feature importance salvo: {save_path}")


def plot_model_comparison(comparison_df: pd.DataFrame,
                         save_path: str) -> None:
    """
    Plota gráfico de barras comparando métricas dos modelos.

    Parameters
    ----------
    comparison_df : pd.DataFrame
        DataFrame com comparação dos modelos
    save_path : str
        Caminho para salvar a figura

    Examples
    --------
    >>> plot_model_comparison(df_comparison, "results/plots/model_comparison.png")
    """
    ensure_dir(os.path.dirname(save_path))

    # Métricas para plotar
    metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'AUC-ROC']

    # Criar figura com subplots
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    axes = axes.ravel()

    # Cores para cada modelo
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c']

    # Plotar cada métrica
    for idx, metric in enumerate(metrics):
        ax = axes[idx]

        # Criar barplot
        bars = ax.bar(comparison_df['Model'], comparison_df[metric],
                     color=colors[:len(comparison_df)])

        # Configurações
        ax.set_ylabel(metric, fontsize=11)
        ax.set_title(f'{metric} Comparison', fontsize=12, fontweight='bold')
        ax.set_ylim([0, 1.0])
        ax.grid(axis='y', alpha=0.3)

        # Adicionar valores nas barras
        for bar, value in zip(bars, comparison_df[metric]):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                   f'{value:.4f}',
                   ha='center', va='bottom', fontsize=9)

        # Rotacionar labels do eixo x
        ax.tick_params(axis='x', rotation=45)

    # Plotar tempo de treinamento no último subplot
    ax = axes[5]
    bars = ax.bar(comparison_df['Model'], comparison_df['Training_Time'],
                 color=colors[:len(comparison_df)])
    ax.set_ylabel('Time (seconds)', fontsize=11)
    ax.set_title('Training Time Comparison', fontsize=12, fontweight='bold')
    ax.grid(axis='y', alpha=0.3)

    for bar, value in zip(bars, comparison_df['Training_Time']):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height + 0.5,
               f'{value:.2f}s',
               ha='center', va='bottom', fontsize=9)

    ax.tick_params(axis='x', rotation=45)

    plt.suptitle('Model Performance Comparison', fontsize=16, fontweight='bold', y=0.995)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"✓ Comparação de modelos salva: {save_path}")


def plot_learning_curves(model: Any,
                         X_train: np.ndarray,
                         y_train: np.ndarray,
                         model_name: str,
                         save_path: str,
                         cv: int = 5) -> None:
    """
    Plota curvas de aprendizado (learning curves).

    Parameters
    ----------
    model : estimator
        Modelo treinado
    X_train : np.ndarray
        Features de treino
    y_train : np.ndarray
        Labels de treino
    model_name : str
        Nome do modelo
    save_path : str
        Caminho para salvar a figura
    cv : int, default=5
        Número de folds para validação cruzada

    Examples
    --------
    >>> plot_learning_curves(knn_model, X_train, y_train, "KNN",
    ...                       "results/plots/learning_curve_knn.png")
    """
    ensure_dir(os.path.dirname(save_path))

    print(f"Gerando curva de aprendizado para {model_name}...")

    # Calcular learning curve
    train_sizes, train_scores, val_scores = learning_curve(
        model, X_train, y_train,
        cv=cv,
        n_jobs=-1,
        train_sizes=np.linspace(0.1, 1.0, 10),
        scoring='accuracy',
        random_state=42
    )

    # Calcular médias e desvios padrão
    train_mean = np.mean(train_scores, axis=1)
    train_std = np.std(train_scores, axis=1)
    val_mean = np.mean(val_scores, axis=1)
    val_std = np.std(val_scores, axis=1)

    # Criar figura
    fig, ax = plt.subplots(figsize=(10, 6))

    # Plotar curvas
    ax.plot(train_sizes, train_mean, 'o-', color='#1f77b4',
           label='Training Score', linewidth=2, markersize=6)
    ax.fill_between(train_sizes, train_mean - train_std, train_mean + train_std,
                    alpha=0.2, color='#1f77b4')

    ax.plot(train_sizes, val_mean, 'o-', color='#ff7f0e',
           label='Cross-Validation Score', linewidth=2, markersize=6)
    ax.fill_between(train_sizes, val_mean - val_std, val_mean + val_std,
                    alpha=0.2, color='#ff7f0e')

    # Configurações
    ax.set_xlabel('Training Set Size', fontsize=12)
    ax.set_ylabel('Accuracy Score', fontsize=12)
    ax.set_title(f'Learning Curves - {model_name}', fontsize=14, fontweight='bold')
    ax.legend(loc='lower right', fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.set_ylim([0.8, 1.01])

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"✓ Curva de aprendizado salva: {save_path}")


def plot_correlation_heatmap(X: np.ndarray,
                            feature_names: List[str],
                            save_path: str,
                            figsize: tuple = (14, 12)) -> None:
    """
    Plota heatmap de correlação das features.

    Parameters
    ----------
    X : np.ndarray
        Features do dataset
    feature_names : list
        Nomes das features
    save_path : str
        Caminho para salvar a figura
    figsize : tuple, default=(14, 12)
        Tamanho da figura

    Examples
    --------
    >>> plot_correlation_heatmap(X, feature_names,
    ...                           "results/plots/correlation_heatmap.png")
    """
    ensure_dir(os.path.dirname(save_path))

    # Criar DataFrame
    df = pd.DataFrame(X, columns=feature_names)

    # Calcular correlação
    corr = df.corr()

    # Criar figura
    fig, ax = plt.subplots(figsize=figsize)

    # Criar heatmap
    sns.heatmap(corr, cmap='coolwarm', center=0,
               square=True, linewidths=0.5,
               cbar_kws={"shrink": 0.8},
               ax=ax, vmin=-1, vmax=1)

    # Configurações
    ax.set_title('Feature Correlation Heatmap', fontsize=14, fontweight='bold')

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"✓ Heatmap de correlação salvo: {save_path}")


def plot_class_distribution(y: np.ndarray,
                           target_names: List[str],
                           save_path: str) -> None:
    """
    Plota distribuição das classes.

    Parameters
    ----------
    y : np.ndarray
        Labels do dataset
    target_names : list
        Nomes das classes
    save_path : str
        Caminho para salvar a figura

    Examples
    --------
    >>> plot_class_distribution(y, target_names,
    ...                          "results/plots/class_distribution.png")
    """
    ensure_dir(os.path.dirname(save_path))

    # Contar classes
    unique, counts = np.unique(y, return_counts=True)

    # Criar figura
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    # Gráfico de barras
    colors = ['#ff7f0e', '#1f77b4']
    bars = ax1.bar([target_names[i] for i in unique], counts, color=colors)
    ax1.set_ylabel('Count', fontsize=12)
    ax1.set_title('Class Distribution (Bar Plot)', fontsize=13, fontweight='bold')
    ax1.grid(axis='y', alpha=0.3)

    # Adicionar valores nas barras
    for bar, count in zip(bars, counts):
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height + 5,
                f'{count}\n({count/sum(counts)*100:.1f}%)',
                ha='center', va='bottom', fontsize=10)

    # Gráfico de pizza
    ax2.pie(counts, labels=[target_names[i] for i in unique],
           autopct='%1.1f%%', colors=colors, startangle=90,
           textprops={'fontsize': 11})
    ax2.set_title('Class Distribution (Pie Chart)', fontsize=13, fontweight='bold')

    plt.suptitle(f'Dataset Class Balance (Total: {len(y)} samples)',
                fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"✓ Distribuição de classes salva: {save_path}")


if __name__ == "__main__":
    # Teste do módulo
    print("Módulo de visualização carregado com sucesso!")
    print("Funções disponíveis:")
    print("  - plot_confusion_matrix()")
    print("  - plot_roc_curves()")
    print("  - plot_feature_importance()")
    print("  - plot_model_comparison()")
    print("  - plot_learning_curves()")
    print("  - plot_correlation_heatmap()")
    print("  - plot_class_distribution()")
