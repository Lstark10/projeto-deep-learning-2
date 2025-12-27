# ✈️ Classificador de Decisão de Clientes em Passagens Aéreas

Um projeto de **Deep Learning** utilizando **PyTorch** para classificar a decisão de clientes em relação à compra de passagens aéreas. O projeto inclui um pipeline completo de Machine Learning com MLOps, desde a análise exploratória de dados (EDA) até o rastreamento de experimentos com MLflow.

## 📋 Índice

- [Visão Geral](#visão-geral)
- [Arquitetura do Projeto](#arquitetura-do-projeto)
- [Dataset](#dataset)
- [Arquitetura da Rede Neural](#arquitetura-da-rede-neural)
- [Instalação](#instalação)
- [Uso](#uso)
- [MLflow e MLOps](#mlflow-e-mlops)
- [Estrutura do Projeto](#estrutura-do-projeto)
- [Tecnologias Utilizadas](#tecnologias-utilizadas)

## 📖 Visão Geral

Este projeto implementa um modelo de **Rede Neural Profunda (DNN)** para classificação multiclasse, capaz de prever a decisão de clientes em relação à compra de passagens aéreas com base em diversas características, incluindo:

- Informações do cliente e da viagem
- Características numéricas (idade, preço, distância, etc.)
- Características categóricas (origem, destino, classe da passagem, etc.)
- Histórico e preferências do cliente

## 🏗️ Arquitetura do Projeto

```mermaid
flowchart TB
    subgraph Data["📊 Dados"]
        A[Dataset CSV] --> B[Análise Exploratória]
        B --> C[Pré-processamento]
    end

    subgraph Preprocessing["⚙️ Pré-processamento"]
        C --> D[MinMaxScaler<br/>Variáveis Numéricas]
        C --> E[OneHotEncoder<br/>Variáveis Categóricas]
        D --> F[Features Processadas]
        E --> F
    end

    subgraph Training["🧠 Treinamento"]
        F --> G[Split Train/Val/Test]
        G --> H[DataLoader PyTorch]
        H --> I[Rede Neural]
        I --> J[Early Stopping]
        J --> K[Modelo Treinado]
    end

    subgraph MLOps["📈 MLOps"]
        K --> L[MLflow Tracking]
        L --> M[Model Registry]
        M --> N[Production Stage]
    end
```

## 📊 Dataset

O dataset `dataset.csv` contém registros de passagens aéreas com informações sobre clientes e suas decisões de compra.

### Características do Dataset

| Tipo       | Descrição                                              |
| ---------- | ------------------------------------------------------ |
| Numéricas  | Idade, preço, distância, duração, etc.                 |
| Categóricas| Origem, destino, classe da passagem, tipo de serviço  |
| Target     | **Decisão do Cliente** (3 classes)                     |

### Split dos Dados

- **70% Treino**: Para aprendizado do modelo
- **15% Validação**: Para tuning e early stopping
- **15% Teste**: Para avaliação final

## 🧠 Arquitetura da Rede Neural

O modelo utiliza uma arquitetura de **Rede Neural Feedforward** com 4 camadas ocultas:

```mermaid
graph LR
    A[Input<br/>N features] --> B[Hidden 1<br/>64 neurons<br/>BatchNorm + ReLU + Dropout]
    B --> C[Hidden 2<br/>32 neurons<br/>BatchNorm + ReLU + Dropout]
    C --> D[Hidden 3<br/>16 neurons<br/>BatchNorm + ReLU + Dropout]
    D --> E[Hidden 4<br/>8 neurons<br/>BatchNorm + ReLU + Dropout]
    E --> F[Output<br/>3 classes<br/>Softmax]
```

### Detalhes da Arquitetura

Cada camada oculta segue o padrão:

```
Linear → BatchNorm1d → ReLU → Dropout(0.2)
```

```mermaid
flowchart LR
    A[Input<br/>n features] --> B[64] --> C[32] --> D[16] --> E[8] --> F[Output<br/>3 classes]
```

> **Legenda:** Os números representam a quantidade de neurônios em cada camada oculta.

### Hiperparâmetros de Treinamento

| Parâmetro               | Valor                       |
| ----------------------- | --------------------------- |
| Otimizador              | Adam                        |
| Learning Rate           | 0.001                       |
| Função de Perda         | CrossEntropyLoss            |
| Batch Size              | 32                          |
| Épocas Máximas          | 100                         |
| Early Stopping Patience | 20 épocas                   |
| Gradient Clipping       | max_norm = 1.0              |
| Dropout Rate            | 0.2                         |

## 🔧 Instalação

### Pré-requisitos

- Python 3.12
- pip

### Passos de Instalação

1. **Clone o repositório:**

```bash
git clone <url-do-repositorio>
cd deeplearning2
```

2. **Instale as dependências:**

```bash
pip install -r requirements.txt
```

## 🚀 Uso

### Treinamento do Modelo

Execute o notebook `modelo.ipynb` sequencialmente para:

1. 📊 Carregar e explorar os dados
2. 📈 Realizar análise exploratória (EDA)
   - Distribuições de variáveis
   - Análise de correlação
   - Testes de hipóteses Chi-quadrado
3. ⚙️ Pré-processar os dados
   - MinMaxScaler para variáveis numéricas
   - OneHotEncoder para variáveis categóricas
4. 🧠 Treinar a rede neural com Early Stopping
5. 📉 Visualizar métricas de treinamento (curvas de loss)
6. 📊 Avaliar o modelo
   - Matriz de confusão
   - Classification report
   - Test accuracy
7. 💾 Salvar o modelo treinado

### Artefatos Gerados

Após o treinamento, os seguintes arquivos são gerados:

- `best_model.pth` - Pesos do melhor modelo
- `preprocessor.pkl` - Pipeline de pré-processamento
- `deeplearning_loss.html` - Gráfico interativo de curvas de loss

## 📈 MLflow e MLOps

### Rastreamento de Experimentos

O projeto utiliza **MLflow** para rastreamento completo de experimentos:

- 📊 **Métricas**: Train loss, validation loss, test loss, test accuracy
- ⚙️ **Hiperparâmetros**: Learning rate, batch size, dropout, arquitetura
- 📁 **Artefatos**: Gráficos, modelos treinados
- 🏷️ **Model Registry**: Versionamento e staging de modelos

### Visualizando Experimentos

Execute o MLflow UI:

```bash
mlflow ui
```

Acesse: `http://localhost:5000`

### Model Registry

O modelo é automaticamente registrado no MLflow Model Registry com:

- **Nome**: `passagens_classifier`
- **Versionamento**: Controle automático de versões
- **Staging**: Promoção para Production (via aliases)

### Exemplo de Uso do Modelo Registrado

```python
import mlflow.pytorch

# Carregar modelo do registro
model_uri = "models:/passagens_classifier/production"
model = mlflow.pytorch.load_model(model_uri)

# Fazer predições
predictions = model(input_tensor)
```

## � Estrutura do Projeto

```
projeto-deep-learning-2/
│
├── 📓 modelo.ipynb              # Notebook principal com EDA e treinamento
├── 🐍 predict.py                # Script de inferência
├── 📊 dataset.csv               # Dataset de passagens aéreas
├── 📦 requirements.txt          # Dependências do projeto
├── 📖 README.md                 # Documentação do projeto
│
├── 🔧 preprocessor.pkl          # Pipeline de pré-processamento (gerado)
├── 🧠 best_model.pth            # Modelo treinado (gerado)
├── 📉 deeplearning_loss.html    # Gráfico de loss (gerado)
└── 📂 mlruns/                   # Diretório do MLflow (gerado)
```

## 🛠️ Tecnologias Utilizadas

| Tecnologia                                                                                                      | Uso                        |
| --------------------------------------------------------------------------------------------------------------- | -------------------------- |
| ![Python](https://img.shields.io/badge/Python-3776AB?style=flat&logo=python&logoColor=white)                    | Linguagem principal        |
| ![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=flat&logo=pytorch&logoColor=white)                 | Framework de Deep Learning |
| ![Pandas](https://img.shields.io/badge/Pandas-150458?style=flat&logo=pandas&logoColor=white)                    | Manipulação de dados       |
| ![Scikit-learn](https://img.shields.io/badge/Scikit--learn-F7931E?style=flat&logo=scikit-learn&logoColor=white) | Pré-processamento          |
| ![Plotly](https://img.shields.io/badge/Plotly-3F4F75?style=flat&logo=plotly&logoColor=white)                    | Visualizações interativas  |
| ![MLflow](https://img.shields.io/badge/MLflow-0194E2?style=flat&logo=mlflow&logoColor=white)                    | MLOps e Tracking           |
| ![NumPy](https://img.shields.io/badge/NumPy-013243?style=flat&logo=numpy&logoColor=white)                       | Computação numérica        |

## 📈 Pipeline de Machine Learning

```mermaid
flowchart LR
    A[📊 Dados] --> B[🔍 EDA] --> C[⚙️ Prep] --> D[🧠 Treino] --> E[📈 MLflow]
```

| Etapa      | Descrição                                        |
| ---------- | ------------------------------------------------ |
| **Dados**  | Carregamento do dataset CSV                      |
| **EDA**    | Análise estatística, visualizações e correlações |
| **Prep**   | Split, encoding e normalização                   |
| **Treino** | Rede neural com validação e early stopping       |
| **MLflow** | Tracking, registry e versionamento               |

## 🎯 Métricas de Avaliação

O modelo é avaliado usando as seguintes métricas:

- **Train Loss**: Perda no conjunto de treinamento
- **Validation Loss**: Perda no conjunto de validação
- **Test Loss**: Perda no conjunto de teste
- **Test Accuracy**: Acurácia no conjunto de teste
- **Confusion Matrix**: Matriz de confusão para análise de erros
- **Classification Report**: Precision, Recall e F1-Score por classe


### Uso de GPU

Para usar GPU em vez de CPU, altere no notebook:

```python
device = "cuda" if torch.cuda.is_available() else "cpu"
```