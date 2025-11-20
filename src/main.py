"""
Main Script - Breast Cancer ML Classifier

Script principal que executa todo o pipeline de Machine Learning:
1. Carregamento de dados
2. Preprocessamento
3. Treinamento dos modelos (KNN, SVM, Random Forest)
4. Avaliação e comparação
5. Geração de visualizações
6. Salvamento de resultados

Autor: IEEE Project Team
Data: 2025
"""

import os
import sys
import json
import time
import warnings
from datetime import datetime

import numpy as np
import pandas as pd

# Importar módulos do projeto
from data_loader import load_breast_cancer_data, get_data_info, print_data_summary
from preprocessing import split_data, scale_features, print_preprocessing_summary
from models import train_knn, train_svm, train_random_forest, save_model, print_models_summary
from evaluation import evaluate_model, compare_models, print_comparison_table, print_detailed_metrics
from visualization import (
    plot_confusion_matrix, plot_roc_curves, plot_feature_importance,
    plot_model_comparison, plot_learning_curves, plot_correlation_heatmap,
    plot_class_distribution
)

# Suprimir warnings
warnings.filterwarnings('ignore')


def print_header(title: str) -> None:
    """Imprime cabeçalho formatado."""
    print("\n" + "="*80)
    print(f"{title.center(80)}")
    print("="*80 + "\n")


def main():
    """
    Função principal que executa todo o pipeline.
    """
    # Timestamp inicial
    start_time = time.time()
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    print_header("BREAST CANCER ML CLASSIFIER - IEEE PROJECT")
    print(f"Início da execução: {timestamp}\n")

    # =========================================================================
    # 1. CARREGAMENTO DOS DADOS
    # =========================================================================
    print_header("ETAPA 1: CARREGAMENTO DOS DADOS")

    X, y, feature_names, target_names = load_breast_cancer_data()
    print_data_summary(X, y, feature_names, target_names)

    # Informações detalhadas
    data_info = get_data_info(X, y, feature_names, target_names)

    # =========================================================================
    # 2. ANÁLISE EXPLORATÓRIA BÁSICA
    # =========================================================================
    print_header("ETAPA 2: ANÁLISE EXPLORATÓRIA")

    # Visualizações iniciais
    print("Gerando visualizações exploratórias...")

    # Distribuição das classes
    plot_class_distribution(y, target_names,
                           'results/plots/class_distribution.png')

    # Heatmap de correlação
    plot_correlation_heatmap(X, feature_names,
                            'results/plots/correlation_heatmap.png')

    print("✓ Visualizações exploratórias concluídas!\n")

    # =========================================================================
    # 3. PREPROCESSAMENTO
    # =========================================================================
    print_header("ETAPA 3: PREPROCESSAMENTO DOS DADOS")

    # Dividir dados em treino e teste
    X_train, X_test, y_train, y_test = split_data(X, y, test_size=0.2, random_state=42)

    # Normalizar features (importante para KNN e SVM)
    X_train_scaled, X_test_scaled, scaler = scale_features(X_train, X_test)

    # Resumo do preprocessamento
    print_preprocessing_summary(X_train, X_test, y_train, y_test,
                               X_train_scaled, X_test_scaled)

    # =========================================================================
    # 4. TREINAMENTO DOS MODELOS
    # =========================================================================
    print_header("ETAPA 4: TREINAMENTO DOS MODELOS")

    # 4.1 KNN (K-Nearest Neighbors)
    print("\n[1/3] Treinando KNN...")
    knn_model, knn_train_results = train_knn(
        X_train_scaled, y_train,
        k_values=[3, 5, 7, 9, 11],
        cv=5
    )

    # 4.2 SVM (Support Vector Machine)
    print("\n[2/3] Treinando SVM...")
    svm_model, svm_train_results = train_svm(
        X_train_scaled, y_train,
        C_values=[0.1, 1, 10, 100],
        gamma_values=['scale', 'auto', 0.001, 0.01],
        cv=5
    )

    # 4.3 Random Forest
    print("\n[3/3] Treinando Random Forest...")
    rf_model, rf_train_results = train_random_forest(
        X_train, y_train,  # Random Forest não precisa de normalização
        n_estimators_values=[50, 100, 200],
        max_depth_values=[None, 10, 20, 30],
        cv=5
    )

    # Resumo do treinamento
    print_models_summary(knn_train_results, svm_train_results, rf_train_results)

    # =========================================================================
    # 5. AVALIAÇÃO DOS MODELOS
    # =========================================================================
    print_header("ETAPA 5: AVALIAÇÃO DOS MODELOS")

    # Avaliar cada modelo
    print("\nAvaliando modelos no conjunto de teste...\n")

    knn_metrics = evaluate_model(knn_model, X_test_scaled, y_test, "KNN")
    knn_metrics['training_time'] = knn_train_results['training_time']

    svm_metrics = evaluate_model(svm_model, X_test_scaled, y_test, "SVM")
    svm_metrics['training_time'] = svm_train_results['training_time']

    rf_metrics = evaluate_model(rf_model, X_test, y_test, "Random_Forest")
    rf_metrics['training_time'] = rf_train_results['training_time']

    # Métricas detalhadas
    print_detailed_metrics(knn_metrics)
    print_detailed_metrics(svm_metrics)
    print_detailed_metrics(rf_metrics)

    # =========================================================================
    # 6. COMPARAÇÃO DOS MODELOS
    # =========================================================================
    print_header("ETAPA 6: COMPARAÇÃO DOS MODELOS")

    # Criar DataFrame comparativo
    models_metrics = {
        'KNN': knn_metrics,
        'SVM': svm_metrics,
        'Random_Forest': rf_metrics
    }

    df_comparison = compare_models(models_metrics)
    print_comparison_table(df_comparison)

    # =========================================================================
    # 7. GERAÇÃO DE VISUALIZAÇÕES
    # =========================================================================
    print_header("ETAPA 7: GERAÇÃO DE VISUALIZAÇÕES")

    print("Gerando todas as visualizações...\n")

    # 7.1 Matrizes de Confusão
    print("[1/6] Gerando matrizes de confusão...")
    plot_confusion_matrix(
        np.array(knn_metrics['confusion_matrix']),
        "KNN", target_names,
        'results/plots/confusion_matrices/knn_confusion_matrix.png'
    )
    plot_confusion_matrix(
        np.array(svm_metrics['confusion_matrix']),
        "SVM", target_names,
        'results/plots/confusion_matrices/svm_confusion_matrix.png'
    )
    plot_confusion_matrix(
        np.array(rf_metrics['confusion_matrix']),
        "Random Forest", target_names,
        'results/plots/confusion_matrices/rf_confusion_matrix.png'
    )

    # 7.2 Curvas ROC
    print("\n[2/6] Gerando curvas ROC comparativas...")
    models_dict = {
        'KNN': knn_model,
        'SVM': svm_model,
        'Random Forest': rf_model
    }
    # Para ROC curves, usamos X_test apropriado para cada modelo
    # KNN e SVM usam dados normalizados, RF usa dados originais
    # Vamos criar uma versão que funciona para todos
    plot_roc_curves(
        {'KNN': knn_model, 'SVM': svm_model},
        X_test_scaled, y_test,
        'results/plots/roc_curves/roc_curves_scaled.png'
    )
    plot_roc_curves(
        {'Random Forest': rf_model},
        X_test, y_test,
        'results/plots/roc_curves/roc_curves_rf.png'
    )
    # Curva ROC combinada (vamos usar scaled para todos por consistência visual)
    models_for_roc = {
        'KNN': knn_model,
        'SVM': svm_model,
        'Random Forest': rf_model
    }
    # Treinar RF com dados scaled apenas para visualização ROC
    from sklearn.ensemble import RandomForestClassifier
    rf_for_roc = RandomForestClassifier(**rf_model.get_params())
    rf_for_roc.fit(X_train_scaled, y_train)
    models_for_roc['Random Forest'] = rf_for_roc
    plot_roc_curves(
        models_for_roc,
        X_test_scaled, y_test,
        'results/plots/roc_curves/roc_curves_all.png'
    )

    # 7.3 Feature Importance (Random Forest)
    print("\n[3/6] Gerando gráfico de feature importance...")
    plot_feature_importance(
        rf_train_results['feature_importance'],
        feature_names,
        'results/plots/feature_importance.png',
        top_n=20
    )

    # 7.4 Comparação de Modelos
    print("\n[4/6] Gerando gráfico de comparação de modelos...")
    plot_model_comparison(
        df_comparison,
        'results/plots/model_comparison.png'
    )

    # 7.5 Learning Curves
    print("\n[5/6] Gerando curvas de aprendizado...")
    plot_learning_curves(
        knn_model, X_train_scaled, y_train, "KNN",
        'results/plots/learning_curve_knn.png'
    )
    plot_learning_curves(
        svm_model, X_train_scaled, y_train, "SVM",
        'results/plots/learning_curve_svm.png'
    )
    plot_learning_curves(
        rf_model, X_train, y_train, "Random Forest",
        'results/plots/learning_curve_rf.png'
    )

    print("\n[6/6] Todas as visualizações foram geradas!")

    # =========================================================================
    # 8. SALVAMENTO DE RESULTADOS
    # =========================================================================
    print_header("ETAPA 8: SALVAMENTO DE RESULTADOS")

    # 8.1 Salvar modelos treinados
    print("Salvando modelos treinados...")
    save_model(knn_model, 'results/models/knn_model.pkl')
    save_model(svm_model, 'results/models/svm_model.pkl')
    save_model(rf_model, 'results/models/rf_model.pkl')
    save_model(scaler, 'results/models/scaler.pkl')

    # 8.2 Salvar tabela de comparação (CSV)
    print("\nSalvando métricas...")
    df_comparison.to_csv('results/metrics/comparison_table.csv', index=False)
    print("✓ Tabela de comparação salva: results/metrics/comparison_table.csv")

    # 8.3 Salvar métricas detalhadas (JSON)
    detailed_metrics = {
        'KNN': {
            'best_params': knn_train_results['best_params'],
            'accuracy': float(knn_metrics['accuracy']),
            'precision': float(knn_metrics['precision']),
            'recall': float(knn_metrics['recall']),
            'f1_score': float(knn_metrics['f1_score']),
            'specificity': float(knn_metrics['specificity']),
            'auc_roc': float(knn_metrics['auc_roc']),
            'confusion_matrix': knn_metrics['confusion_matrix'],
            'training_time': float(knn_train_results['training_time']),
            'prediction_time': float(knn_metrics['prediction_time']),
            'cv_best_score': float(knn_train_results['best_score'])
        },
        'SVM': {
            'best_params': svm_train_results['best_params'],
            'accuracy': float(svm_metrics['accuracy']),
            'precision': float(svm_metrics['precision']),
            'recall': float(svm_metrics['recall']),
            'f1_score': float(svm_metrics['f1_score']),
            'specificity': float(svm_metrics['specificity']),
            'auc_roc': float(svm_metrics['auc_roc']),
            'confusion_matrix': svm_metrics['confusion_matrix'],
            'training_time': float(svm_train_results['training_time']),
            'prediction_time': float(svm_metrics['prediction_time']),
            'cv_best_score': float(svm_train_results['best_score'])
        },
        'Random_Forest': {
            'best_params': rf_train_results['best_params'],
            'accuracy': float(rf_metrics['accuracy']),
            'precision': float(rf_metrics['precision']),
            'recall': float(rf_metrics['recall']),
            'f1_score': float(rf_metrics['f1_score']),
            'specificity': float(rf_metrics['specificity']),
            'auc_roc': float(rf_metrics['auc_roc']),
            'confusion_matrix': rf_metrics['confusion_matrix'],
            'training_time': float(rf_train_results['training_time']),
            'prediction_time': float(rf_metrics['prediction_time']),
            'cv_best_score': float(rf_train_results['best_score']),
            'feature_importance': rf_train_results['feature_importance'].tolist()
        },
        'metadata': {
            'dataset': 'Breast Cancer Wisconsin (Diagnostic)',
            'n_samples': int(X.shape[0]),
            'n_features': int(X.shape[1]),
            'n_train': int(X_train.shape[0]),
            'n_test': int(X_test.shape[0]),
            'target_names': target_names,
            'class_distribution': {
                target_names[0]: int(data_info['class_distribution'][target_names[0]]),
                target_names[1]: int(data_info['class_distribution'][target_names[1]])
            },
            'execution_timestamp': timestamp,
            'random_state': 42
        }
    }

    with open('results/metrics/detailed_metrics.json', 'w', encoding='utf-8') as f:
        json.dump(detailed_metrics, f, indent=2, ensure_ascii=False)
    print("✓ Métricas detalhadas salvas: results/metrics/detailed_metrics.json")

    # =========================================================================
    # 9. RESUMO FINAL
    # =========================================================================
    print_header("RESUMO FINAL - RESULTADOS")

    print("\n📊 MELHORES RESULTADOS POR MÉTRICA:\n")

    best_accuracy = df_comparison.loc[df_comparison['Accuracy'].idxmax()]
    best_f1 = df_comparison.loc[df_comparison['F1-Score'].idxmax()]
    best_auc = df_comparison.loc[df_comparison['AUC-ROC'].idxmax()]
    fastest_train = df_comparison.loc[df_comparison['Training_Time'].idxmin()]

    print(f"🏆 Melhor Acurácia: {best_accuracy['Model']} ({best_accuracy['Accuracy']:.4f})")
    print(f"🏆 Melhor F1-Score: {best_f1['Model']} ({best_f1['F1-Score']:.4f})")
    print(f"🏆 Melhor AUC-ROC: {best_auc['Model']} ({best_auc['AUC-ROC']:.4f})")
    print(f"⚡ Treinamento mais rápido: {fastest_train['Model']} ({fastest_train['Training_Time']:.2f}s)")

    print("\n📁 ARQUIVOS GERADOS:\n")
    print("  Modelos:")
    print("    - results/models/knn_model.pkl")
    print("    - results/models/svm_model.pkl")
    print("    - results/models/rf_model.pkl")
    print("    - results/models/scaler.pkl")

    print("\n  Métricas:")
    print("    - results/metrics/comparison_table.csv")
    print("    - results/metrics/detailed_metrics.json")

    print("\n  Visualizações:")
    print("    - results/plots/class_distribution.png")
    print("    - results/plots/correlation_heatmap.png")
    print("    - results/plots/confusion_matrices/ (3 matrizes)")
    print("    - results/plots/roc_curves/ (3 curvas ROC)")
    print("    - results/plots/feature_importance.png")
    print("    - results/plots/model_comparison.png")
    print("    - results/plots/learning_curve_*.png (3 curvas)")

    # Tempo total
    total_time = time.time() - start_time
    print(f"\n⏱️  Tempo total de execução: {total_time:.2f} segundos ({total_time/60:.2f} minutos)")

    print_header("EXECUÇÃO CONCLUÍDA COM SUCESSO!")

    print("\n✅ Todos os modelos foram treinados e avaliados.")
    print("✅ Todas as visualizações foram geradas.")
    print("✅ Todos os resultados foram salvos.")
    print("\n🎯 O projeto está pronto para o artigo IEEE!\n")

    return {
        'models': {'KNN': knn_model, 'SVM': svm_model, 'Random_Forest': rf_model},
        'metrics': models_metrics,
        'comparison': df_comparison,
        'total_time': total_time
    }


if __name__ == "__main__":
    try:
        results = main()
        sys.exit(0)
    except Exception as e:
        print(f"\n❌ ERRO durante a execução: {str(e)}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
