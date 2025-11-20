# Projeto Machine Learning - Detecção de Câncer de Mama

![Python](https://img.shields.io/badge/python-3.8+-blue.svg)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3.0-orange.svg)
![NumPy](https://img.shields.io/badge/NumPy-1.24.0-blue.svg)
![Pandas](https://img.shields.io/badge/Pandas-2.0.0-blue.svg)
![Status](https://img.shields.io/badge/status-complete-success.svg)
![License](https://img.shields.io/badge/license-MIT-green.svg)

## 📋 Índice

- [Descrição do Projeto](#-descrição-do-projeto)
- [Dataset](#-dataset)
- [Modelos Implementados](#-modelos-implementados)
- [Estrutura do Projeto](#-estrutura-do-projeto)
- [Instalação](#-instalação)
- [Como Executar](#-como-executar)
- [Resultados](#-resultados)
- [Tecnologias Utilizadas](#-tecnologias-utilizadas)
- [Reprodutibilidade](#-reprodutibilidade)
- [Autores](#-autores)

## 📝 Descrição do Projeto

Este projeto acadêmico implementa e compara **três algoritmos de Machine Learning** para classificação de tumores de mama como **benignos** ou **malignos**, utilizando o dataset Breast Cancer Wisconsin (Diagnostic). O objetivo é avaliar o desempenho de diferentes modelos e fornecer uma análise comparativa detalhada adequada para publicação científica.

### 🎯 Problema

A detecção precoce do câncer de mama é crucial para o tratamento eficaz. Este projeto utiliza características computadas a partir de imagens digitalizadas de amostras de células para classificar tumores como:

- **Maligno (0)**: Tumor cancerígeno
- **Benigno (1)**: Tumor não-cancerígeno

## 📊 Dataset

### Breast Cancer Wisconsin (Diagnostic) Dataset

O dataset é carregado automaticamente via `scikit-learn.datasets` e **não requer download manual**.

**Características do Dataset:**
- **Fonte**: [UCI Machine Learning Repository](https://archive.ics.uci.edu/ml/datasets/Breast+Cancer+Wisconsin+(Diagnostic)) via scikit-learn
- **Instâncias**: 569 amostras
  - Benignos: 357 (62.7%)
  - Malignos: 212 (37.3%)
- **Features**: 30 características numéricas calculadas a partir de imagens de células
- **Target**: Classificação binária (0 = maligno, 1 = benigno)
- **Valores Faltantes**: Nenhum
- **Características**: Real-valued

**Features incluem:**
- Raio (radius)
- Textura (texture)
- Perímetro (perimeter)
- Área (area)
- Suavidade (smoothness)
- Compacidade (compactness)
- Concavidade (concavity)
- Pontos côncavos (concave points)
- Simetria (symmetry)
- Dimensão fractal (fractal dimension)

Para cada característica são calculados: **mean**, **standard error** e **worst** (média dos 3 maiores valores).

**Carregamento Automático:**
```python
from sklearn.datasets import load_breast_cancer
data = load_breast_cancer()
```

## 🤖 Modelos Implementados

### 1. K-Nearest Neighbors (KNN)
- Algoritmo baseado em instâncias
- **Hiperparâmetros otimizados**:
  - k ∈ {3, 5, 7, 9, 11}
  - weights ∈ {uniform, distance}
  - metric ∈ {euclidean, manhattan}
- Validação cruzada 5-fold estratificada
- **Melhor resultado**: k=3, weights=uniform, metric=manhattan

### 2. Support Vector Machine (SVM)
- Kernel RBF (Radial Basis Function)
- **Hiperparâmetros otimizados**:
  - C ∈ {0.1, 1, 10, 100}
  - gamma ∈ {'scale', 'auto', 0.001, 0.01}
- Grid Search com validação cruzada
- **Melhor resultado**: C=10, gamma=0.01

### 3. Random Forest
- Ensemble de árvores de decisão
- **Hiperparâmetros otimizados**:
  - n_estimators ∈ {50, 100, 200}
  - max_depth ∈ {None, 10, 20, 30}
  - min_samples_split ∈ {2, 5, 10}
  - min_samples_leaf ∈ {1, 2, 4}
  - max_features ∈ {'sqrt', 'log2'}
- Análise de importância das features
- **Melhor resultado**: n_estimators=100, max_depth=None

## 📁 Estrutura do Projeto

```
breast-cancer-ml-classifier/
│
├── README.md                          # Este arquivo
├── requirements.txt                   # Dependências Python
├── .gitignore                        # Arquivos ignorados pelo Git
├── especificacoes.md                 # Especificações detalhadas do projeto
│
├── data/                             # Dataset (carregado via scikit-learn)
│   └── .gitkeep
│
├── notebooks/                        # Jupyter Notebooks
│   ├── 01_analise_exploratoria.ipynb    # Análise exploratória completa
│   └── 02_experimentos_modelos.ipynb    # Treinamento e avaliação dos modelos
│
├── src/                              # Código fonte Python
│   ├── __init__.py                   # Inicialização do pacote
│   ├── data_loader.py                # Funções para carregar dados
│   ├── preprocessing.py              # Pré-processamento e normalização
│   ├── models.py                     # Treinamento dos 3 modelos
│   ├── evaluation.py                 # Cálculo de métricas
│   ├── visualization.py              # Geração de todos os gráficos
│   └── main.py                       # Script principal (pipeline completo)
│
└── results/                          # Resultados gerados após execução
    ├── metrics/                      # Métricas numéricas
    │   ├── comparison_table.csv      # Tabela comparativa dos modelos
    │   └── detailed_metrics.json     # Métricas detalhadas em JSON
    ├── plots/                        # Todas as visualizações
    │   ├── confusion_matrices/       # 3 matrizes de confusão (PNG)
    │   ├── roc_curves/              # Curvas ROC (PNG)
    │   ├── feature_importance.png    # Top 20 features importantes
    │   ├── model_comparison.png      # Comparação visual dos modelos
    │   ├── class_distribution.png    # Distribuição das classes
    │   ├── correlation_heatmap.png   # Correlação entre features
    │   └── learning_curve_*.png      # Curvas de aprendizado (3 arquivos)
    └── models/                       # Modelos treinados salvos
        ├── knn_model.pkl
        ├── svm_model.pkl
        ├── rf_model.pkl
        └── scaler.pkl
```

## 🔧 Instalação

### Pré-requisitos

- **Python 3.8 ou superior**
- **pip** (gerenciador de pacotes Python)
- **Git** (para clonar o repositório)

### Passo a Passo

#### 1️⃣ Clone o repositório

```bash
git clone https://github.com/kauecavalcante/breast-cancer-ml-classifier.git
cd breast-cancer-ml-classifier
```

#### 2️⃣ (Recomendado) Crie um ambiente virtual

**Linux/Mac:**
```bash
python3 -m venv venv
source venv/bin/activate
```

**Windows:**
```bash
python -m venv venv
venv\Scripts\activate
```

#### 3️⃣ Instale as dependências

```bash
pip install -r requirements.txt
```

**Dependências instaladas:**
- numpy >= 1.24.0
- pandas >= 2.0.0
- scikit-learn >= 1.3.0
- matplotlib >= 3.7.0
- seaborn >= 0.12.0
- jupyter >= 1.0.0
- joblib >= 1.3.0

## 🚀 Como Executar

### Opção 1: Script Principal (Recomendado)

Execute o **pipeline completo** de treinamento, avaliação e visualização:

```bash
python src/main.py
```

**O script irá:**
1. ✅ Carregar o dataset automaticamente (scikit-learn)
2. ✅ Realizar análise exploratória inicial
3. ✅ Preprocessar os dados (normalização, divisão treino/teste)
4. ✅ Treinar os 3 modelos com Grid Search
5. ✅ Avaliar todos os modelos com múltiplas métricas
6. ✅ Gerar 13 visualizações em alta resolução
7. ✅ Salvar resultados em `results/`
8. ✅ Exibir resumo comparativo no terminal

**⏱️ Tempo estimado de execução**: ~30 segundos

**Saída esperada:**
```
================================================================================
                   BREAST CANCER ML CLASSIFIER - IEEE PROJECT
================================================================================

Carregando dataset Breast Cancer Wisconsin...
✓ Dataset carregado com sucesso!
  - Total de amostras: 569
  - Total de features: 30

[... processo de treinamento ...]

📊 MELHORES RESULTADOS POR MÉTRICA:

🏆 Melhor Acurácia: SVM (0.9825)
🏆 Melhor F1-Score: SVM (0.9861)
🏆 Melhor AUC-ROC: SVM (0.9977)
⚡ Treinamento mais rápido: SVM (0.11s)

✅ Todos os modelos foram treinados e avaliados.
✅ Todas as visualizações foram geradas.
✅ Todos os resultados foram salvos.
```

### Opção 2: Jupyter Notebooks (Análise Interativa)

Para análise exploratória detalhada e experimentação passo a passo:

```bash
jupyter notebook
```

**Notebooks disponíveis:**

1. **`01_analise_exploratoria.ipynb`**
   - Carregamento e inspeção dos dados
   - Estatísticas descritivas
   - Análise de correlação
   - Visualizações exploratórias
   - Análise de balanceamento das classes
   - Identificação de outliers

2. **`02_experimentos_modelos.ipynb`**
   - Preprocessamento completo
   - Treinamento detalhado dos 3 modelos
   - Otimização de hiperparâmetros
   - Avaliação com múltiplas métricas
   - Geração de todas as visualizações
   - Comparação e discussão dos resultados

### Opção 3: Executar módulos individuais

```bash
# Apenas carregar dados
python -c "from src.data_loader import load_breast_cancer_data; load_breast_cancer_data()"

# Testar preprocessamento
python -c "from src import preprocessing"

# Treinar apenas um modelo
python -c "from src.models import train_knn; from src.data_loader import load_breast_cancer_data; from src.preprocessing import split_data, scale_features; X, y, _, _ = load_breast_cancer_data(); X_train, X_test, y_train, y_test = split_data(X, y); X_train_s, X_test_s, _ = scale_features(X_train, X_test); train_knn(X_train_s, y_train)"
```

## 📈 Resultados

### Métricas de Avaliação

Para cada modelo, são calculadas as seguintes métricas:

| Métrica | Descrição |
|---------|-----------|
| **Acurácia** | Proporção de predições corretas |
| **Precisão** | Proporção de positivos verdadeiros entre predições positivas |
| **Recall (Sensibilidade)** | Proporção de positivos verdadeiros detectados |
| **F1-Score** | Média harmônica entre precisão e recall |
| **Especificidade** | Proporção de negativos verdadeiros |
| **AUC-ROC** | Área sob a curva ROC |
| **Matriz de Confusão** | TP, TN, FP, FN |
| **Tempo de Treinamento** | Duração do treinamento (segundos) |
| **Tempo de Predição** | Duração da inferência (segundos) |

### Comparação dos Modelos

Após a execução do `main.py`, os resultados são salvos em `results/metrics/comparison_table.csv`:

| Modelo | Acurácia | Precisão | Recall | F1-Score | AUC-ROC | Tempo Treino |
|--------|----------|----------|--------|----------|---------|--------------|
| **SVM** | **98.25%** | **98.61%** | **98.61%** | **98.61%** | **99.77%** | **0.11s** |
| KNN | 96.49% | 95.95% | 98.61% | 97.26% | 97.14% | 2.04s |
| Random Forest | 95.61% | 95.89% | 97.22% | 96.55% | 99.24% | 21.75s |

**🏆 Melhor Modelo Global: SVM**
- Melhor acurácia, precisão e AUC-ROC
- Treinamento mais rápido
- Predição mais rápida

### Arquivos de Resultados Gerados

**Métricas:**
- `results/metrics/comparison_table.csv` - Tabela comparativa
- `results/metrics/detailed_metrics.json` - Métricas detalhadas + metadados

**Visualizações (13 arquivos PNG em alta resolução - DPI 300):**
- `results/plots/class_distribution.png` - Distribuição das classes
- `results/plots/correlation_heatmap.png` - Correlação entre features
- `results/plots/feature_importance.png` - Top 20 features (Random Forest)
- `results/plots/model_comparison.png` - Comparação visual dos modelos
- `results/plots/confusion_matrices/knn_confusion_matrix.png` - Matriz KNN
- `results/plots/confusion_matrices/svm_confusion_matrix.png` - Matriz SVM
- `results/plots/confusion_matrices/rf_confusion_matrix.png` - Matriz RF
- `results/plots/roc_curves/roc_curves_all.png` - ROC comparativa
- `results/plots/learning_curve_knn.png` - Learning curve KNN
- `results/plots/learning_curve_svm.png` - Learning curve SVM
- `results/plots/learning_curve_rf.png` - Learning curve RF

**Modelos Treinados:**
- `results/models/knn_model.pkl` - Modelo KNN
- `results/models/svm_model.pkl` - Modelo SVM
- `results/models/rf_model.pkl` - Modelo Random Forest
- `results/models/scaler.pkl` - StandardScaler ajustado

## 🛠️ Tecnologias Utilizadas

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-150458?style=for-the-badge&logo=pandas&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-F37626?style=for-the-badge&logo=jupyter&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-11557c?style=for-the-badge)

**Bibliotecas Principais:**
- **Python 3.8+**: Linguagem de programação
- **NumPy**: Computação numérica e arrays
- **Pandas**: Manipulação e análise de dados
- **scikit-learn**: Algoritmos de ML, métricas e preprocessamento
- **Matplotlib**: Visualizações básicas
- **Seaborn**: Visualizações estatísticas avançadas
- **Jupyter**: Notebooks interativos para análise
- **Joblib**: Serialização eficiente de modelos

## 🔄 Reprodutibilidade

O projeto garante **100% de reprodutibilidade** através de:

✅ `random_state=42` fixo em **todas** as operações aleatórias
✅ Mesma divisão treino/teste (80/20 estratificada)
✅ Mesma estratégia de validação cruzada (5-fold estratificada)
✅ Configurações de hiperparâmetros documentadas
✅ Versões específicas das dependências no `requirements.txt`
✅ Pipeline deterministico em `src/main.py`

**Para reproduzir os resultados exatos:**
```bash
pip install -r requirements.txt
python src/main.py
```

## ✅ Boas Práticas Implementadas

- ✅ **Código modular**: Separação clara de responsabilidades
- ✅ **Docstrings**: Documentação em todas as funções
- ✅ **Type hints**: Tipagem para maior clareza
- ✅ **PEP 8**: Estilo de código Python padrão
- ✅ **Logging**: Mensagens de progresso durante execução
- ✅ **Error handling**: Tratamento de erros
- ✅ **DRY principle**: Código reutilizável
- ✅ **Git**: Controle de versão
- ✅ **Virtual environment**: Isolamento de dependências

## 👥 Autores

Projeto desenvolvido para fins acadêmicos.

**Contato:**
- GitHub: [Kauê Cavalcante](https://github.com/kauecavalcante)
- Para dúvidas, abra uma [issue](https://github.com/seu-usuario/breast-cancer-ml-classifier/issues)

## 📄 Licença

Este projeto está licenciado sob a Licença MIT - veja o arquivo LICENSE para detalhes.

Desenvolvido para fins educacionais e de pesquisa.

## 📚 Referências

- [Breast Cancer Wisconsin Dataset - UCI ML Repository](https://archive.ics.uci.edu/ml/datasets/Breast+Cancer+Wisconsin+(Diagnostic))
- [scikit-learn Documentation](https://scikit-learn.org/stable/)
- [Python Data Science Handbook](https://jakevdp.github.io/PythonDataScienceHandbook/)

---

## 📝 Informações Adicionais

**Dataset**: Breast Cancer Wisconsin (Diagnostic)
**Modelos**: KNN, SVM (RBF), Random Forest
**Objetivo**: Classificação binária (maligno vs benigno)
**Métricas**: Acurácia, Precisão, Recall, F1-Score, AUC-ROC
**Instâncias**: 569 amostras
**Features**: 30 características numéricas

**Status**: ✅ Projeto Completo e Testado

---

<p align="center">
  Desenvolvido para Machine Learning
</p>
