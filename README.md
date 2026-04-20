# Rede Neural para Previsão de Inundações em Rios

Este projeto apresenta um protótipo metodológico de previsão de inundações em rios utilizando rede neural artificial.

## Objetivo

Desenvolver um pipeline inicial de modelagem capaz de prever risco de inundação a partir de variáveis hidrológicas, climáticas e topográficas.

## Observação importante

Como os dados reais ainda não foram disponibilizados, foi utilizada uma base sintética para validar a metodologia, a estrutura dos dados e o fluxo de treinamento do modelo.

## Variáveis utilizadas

- mês
- chuva acumulada em 24h
- chuva acumulada em 72h
- nível do rio
- vazão
- umidade do solo
- declividade
- altitude
- área da bacia
- uso do solo urbano
- temperatura
- risco_score

## Etapas do projeto

1. Construção da base sintética
2. Leitura e tratamento dos dados
3. Separação entre treino e teste
4. Normalização dos atributos
5. Treinamento de rede neural com `MLPClassifier`
6. Avaliação por matriz de confusão e relatório de classificação
7. Análise de importância aproximada das variáveis

## Resultados iniciais

O modelo apresentou bom desempenho na base sintética, com baixa taxa de erro e boa identificação dos casos de inundação. Esses resultados devem ser interpretados como validação metodológica preliminar, e não como desempenho final em dados reais.

## Arquivos do repositório

- `treinar_rede_neural_inundacao.py`: script principal do modelo
- `base_sintetica_inundacao.csv`: base sintética utilizada
- `importancia_variaveis.csv`: importância aproximada das variáveis
- `matriz_confusao.png`: matriz de confusão gerada pelo modelo
- `importancia_variaveis.png`: gráfico da importância das variáveis

## Tecnologias utilizadas

- Python
- Pandas
- Matplotlib
- Scikit-learn

## Próximos passos

Quando os dados reais forem disponibilizados, o pipeline será adaptado para treinamento e avaliação em cenário real, com revisão das variáveis de entrada e da metodologia de validação.