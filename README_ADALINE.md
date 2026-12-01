# Problema 1 --- Classificação com ADALINE

## Descrição

Este projeto implementa uma rede **ADALINE** para classificar amostras
do conjunto de dados **Ionosphere**, distinguindo as classes Good e Bad.

## Tecnologias

-   Python
-   NumPy e Pandas
-   Matplotlib e Seaborn
-   Scikit-learn
-   ucimlrepo

## Etapas desenvolvidas

-   Carregamento do dataset Ionosphere.
-   Conversão dos rótulos para formato bipolar: Good (+1) e Bad (-1).
-   Verificação e remoção de atributo constante.
-   Divisão em treinamento (80%) e teste (20%).
-   Normalização Z-score.
-   Treinamento da ADALINE com diferentes taxas de aprendizagem.
-   Comparação da convergência pelo erro quadrático médio (MSE).
-   Avaliação com matriz de confusão e métricas de classificação.

## Configuração

Foram testadas as taxas de aprendizagem `0.0001`, `0.001`, `0.01`,
`0.05` e `0.1`, com 200 épocas. A taxa selecionada foi **0.1**, por
apresentar o menor MSE final.

## Resultados

No conjunto de teste, com 71 amostras, o modelo obteve:

  Métrica                     Resultado
  ------------------------ ------------
  Acurácia                   **91,55%**
  F1-score --- Good (+1)         0,9348
  F1-score --- Bad (-1)          0,8800

Matriz de confusão:

``` text
[[43  3]
 [ 3 22]]
```

## Como executar

Instale as dependências:

``` bash
pip install numpy pandas matplotlib seaborn scikit-learn ucimlrepo
```

Abra `problema1_adaline.ipynb` no Jupyter Notebook ou Visual Studio Code
e execute as células em ordem. O dataset Ionosphere é obtido pelo pacote
`ucimlrepo`.

## Arquivo principal

-   `problema1_adaline.ipynb` --- notebook com carregamento e preparação
    dos dados, treinamento da ADALINE e avaliação do classificador.
