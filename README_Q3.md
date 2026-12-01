# Problema 3 --- Rede CNN para Classificação de Uso e Cobertura do Solo

## Descrição

Este projeto implementa uma Rede Neural Convolucional (CNN) utilizando
**PyTorch** para classificar imagens de satélite do conjunto de dados
**EuroSAT RGB**. O objetivo é reconhecer automaticamente diferentes
categorias de uso e cobertura do solo a partir de imagens coloridas.

O notebook `Q3.ipynb` contém a preparação dos dados, a implementação e o
treinamento de uma CNN, além da avaliação do modelo no conjunto de
teste.

> **Status:** a primeira versão da CNN, sem Data Augmentation, está
> implementada e avaliada. A segunda versão com Data Augmentation e a
> comparação entre os modelos ainda precisam ser desenvolvidas para
> concluir todo o objetivo descrito na introdução do notebook.

## Dataset

É utilizado o EuroSAT RGB, carregado automaticamente pela classe
`datasets.EuroSAT` do Torchvision.

-   Total: **27.000 imagens**
-   Formato: imagens RGB de **64 × 64 pixels**
-   Número de classes: **10**

Classes:

1.  `AnnualCrop`
2.  `Forest`
3.  `HerbaceousVegetation`
4.  `Highway`
5.  `Industrial`
6.  `Pasture`
7.  `PermanentCrop`
8.  `Residential`
9.  `River`
10. `SeaLake`

O notebook utiliza `./data` como diretório para armazenar o conjunto de
dados.

## Tecnologias e bibliotecas

-   Python
-   PyTorch
-   Torchvision
-   NumPy
-   Pandas
-   Matplotlib
-   Seaborn
-   Scikit-learn
-   tqdm

## Preparação dos dados

O processamento implementado no notebook inclui:

1.  Carregamento do EuroSAT RGB.
2.  Análise da distribuição das classes e visualização de amostras.
3.  Divisão estratificada dos dados:
    -   70% para treinamento --- 18.900 imagens;
    -   15% para validação --- 4.050 imagens;
    -   15% para teste --- 4.050 imagens.
4.  Conversão das imagens para tensores com `ToTensor()`.
5.  Normalização Z-score dos canais RGB, com média e desvio-padrão
    calculados somente sobre o conjunto de treinamento.
6.  Criação dos `DataLoaders` com mini-batches de 64 imagens.

A semente aleatória definida é `42`. O notebook seleciona CUDA quando
disponível e, caso contrário, utiliza CPU.

## Arquitetura da CNN

A primeira arquitetura possui três camadas convolucionais:

  Camada       Entrada   Filtros de saída
  -------- ----------- ------------------
  Conv1       3 canais                 32
  Conv2      32 canais                 64
  Conv3      64 canais                128

Parâmetros e operações:

-   Convoluções com filtros 3 × 3, stride 1 e padding 1.
-   Ativação ReLU após cada convolução.
-   Max Pooling 2 × 2 com stride 2 após cada bloco convolucional.
-   Flatten dos mapas de características.
-   Camada totalmente conectada com 128 neurônios e ReLU.
-   Camada de saída com 10 neurônios, um para cada classe.

## Configuração do treinamento

-   Função de perda: `CrossEntropyLoss`.
-   Otimizador: `Adam`.
-   Taxa de aprendizado: `0.001`.
-   Número máximo de épocas: `30`.
-   Tamanho do mini-batch: `64`.
-   Critério de seleção do melhor modelo: menor loss no conjunto de
    validação.

Os pesos selecionados são salvos no arquivo `melhor_cnn_eurosat.pth`.

## Resultados da primeira CNN

A avaliação registrada no notebook para o conjunto de teste apresentou:

  Métrica              Resultado
  ----------------- ------------
  Acurácia global     **90,47%**
  Precisão macro          0,9053
  Recall macro            0,9008
  F1-score macro          0,9011

A menor loss de validação registrada foi **0,3376**, na **7ª época**.

A análise das curvas de aprendizado aponta sinais de overfitting nas
épocas posteriores: a loss de treinamento continua diminuindo e a
acurácia de treinamento se aproxima de 100%, enquanto a loss de
validação oscila e a acurácia de validação permanece próxima de 89%.

Esses resultados se referem somente à primeira CNN, sem Data
Augmentation.

## Como executar

1.  Instale Python e configure um ambiente virtual.
2.  Instale as bibliotecas necessárias.
3.  Abra `Q3.ipynb` no Jupyter Notebook ou no Visual Studio Code.
4.  Execute as células na ordem apresentada.
5.  O conjunto EuroSAT será baixado automaticamente para `./data`, caso
    ainda não esteja disponível.

Instalação das dependências principais:

``` bash
pip install torch torchvision numpy pandas matplotlib seaborn scikit-learn tqdm
```

O suporte a CUDA depende da compatibilidade entre a versão do PyTorch
instalada, os drivers e o ambiente de hardware. Sem CUDA disponível, o
notebook utiliza CPU.

## Estrutura esperada do projeto

``` text
projeto/
├── Q3.ipynb
├── README.md
├── data/
│   └── EuroSAT/
└── melhor_cnn_eurosat.pth
```

Os diretórios e o arquivo de pesos são gerados durante a execução,
conforme o ambiente utilizado.

## Etapas pendentes para conclusão

Para completar o objetivo proposto no notebook, ainda é necessário:

1.  Implementar uma segunda versão da CNN com técnicas de Data
    Augmentation aplicadas ao conjunto de treinamento.
2.  Treinar e validar essa segunda versão, mantendo a divisão dos dados
    e os critérios de avaliação comparáveis.
3.  Avaliar a segunda CNN no conjunto de teste.
4.  Comparar os resultados dos dois modelos por meio das métricas,
    curvas de aprendizado e matrizes de confusão.
5.  Completar a discussão dos resultados e a conclusão geral.

A comparação deve permitir verificar se o aumento de dados contribui
para melhorar a generalização do modelo e reduzir os sinais de
overfitting.

## Arquivo principal

-   `Q3.ipynb` --- notebook com o desenvolvimento experimental da
    classificação de imagens do EuroSAT.
