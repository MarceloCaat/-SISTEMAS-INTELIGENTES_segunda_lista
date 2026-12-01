# Problema 2 --- MLP para Detecção de Intrusão em Redes

## Descrição

Projeto de classificação binária com uma rede neural MLP, desenvolvida
em PyTorch, para identificar conexões normais e ataques em redes de
computadores utilizando o dataset **NSL-KDD**.

## Tecnologias

-   Python
-   PyTorch
-   Pandas e NumPy
-   Scikit-learn
-   Matplotlib e Seaborn
-   KaggleHub

## Etapas desenvolvidas

-   Download e carregamento do NSL-KDD.
-   Análise exploratória dos dados.
-   Conversão dos rótulos para classificação binária: normal (0) e
    ataque (1).
-   Divisão dos dados em treinamento, validação e teste.
-   One-Hot Encoding das variáveis categóricas e normalização Z-score
    das numéricas.
-   Implementação e treinamento de uma MLP com Early Stopping.
-   Avaliação com matriz de confusão e métricas de classificação.

## Modelo

A rede possui duas camadas ocultas, com 128 e 64 neurônios, funções ReLU
e Dropout. A saída contém um neurônio para classificação binária.

O treinamento utiliza Adam, taxa de aprendizado de 0,001, mini-batches
de 256 amostras e função de perda `BCEWithLogitsLoss` com ponderação da
classe ataque.

## Resultados

No conjunto de teste, utilizando limiar de decisão 0,5, foram obtidos:

  Métrica      Resultado
  ---------- -----------
  Acurácia        0,8068
  Precisão        0,9618
  Recall          0,6879
  F1-score        0,8021

O modelo apresentou alta precisão para a classe ataque, mas o recall
indica que parte dos ataques não foi identificada. Esse aspecto é
especialmente relevante em um sistema de detecção de intrusão.

## Como executar

Instale as dependências:

``` bash
pip install kagglehub pandas numpy matplotlib seaborn scikit-learn torch
```

Abra `Projeto_MLP_Deteccao_Intrusao_NSL-KDD.ipynb` no Jupyter Notebook
ou Visual Studio Code e execute as células em ordem. O notebook utiliza
KaggleHub para baixar o dataset NSL-KDD; pode ser necessário configurar
o acesso ao Kaggle no ambiente.

## Arquivo principal

-   `Projeto_MLP_Deteccao_Intrusao_NSL-KDD.ipynb` --- notebook com o
    processamento dos dados, implementação, treinamento e avaliação da
    MLP.
