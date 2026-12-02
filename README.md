# Previsor de Rerun de Personagens — Genshin Impact

Avaliação 2 (AV2) — Redes Neurais

## Integrantes

- Pedro Artur Rolemberg F. Nogueira
- Pedro Antonio da Silva Izidio
- Marcos Celestino Tavares
- Alfred

Turma: 6º Período — Data: 28/11/2026

## Descrição do problema

Dado o histórico de banners de um personagem jogável de Genshin Impact, o
sistema prevê se esse personagem terá um **rerun** (banner repetido) no
próximo patch do jogo. É um problema de **classificação binária** com
componente de ranking: além de classificar, o modelo ordena os personagens
por probabilidade de rerun dentro de cada raridade (5★ e 4★), o que é
diretamente útil para jogadores planejarem suas economias dentro do jogo.

- **Entrada:** vetor de 10 features numéricas causais descrevendo o estado
  de um personagem antes de uma versão-alvo (tempo desde o último banner,
  histórico de espera, raridade, número de reruns anteriores etc.).
- **Saída:** probabilidade de rerun (0 a 1) e, a partir de um limiar,
  classificação binária (terá / não terá rerun).

## Dados

- **Origem:** `data/raw/genshin_banners_timeline.csv`, construído a partir
  do histórico público de banners divulgado oficialmente pela desenvolvedora
  do jogo (HoYoverse).
- **Quantidade:** 540 registros brutos (linhas de banner), expandidos para
  um painel Personagem × Versão de 3.057 observações após a etapa de
  construção do dataset.
- **Classes:** `y = 1` (personagem teve rerun naquela versão) / `y = 0`
  (não teve). Problema fortemente desbalanceado — prevalência de
  aproximadamente 8% a 13% dependendo do recorte (treino/val/teste).
- **Formato:** tabular (CSV → Parquet nas etapas intermediárias).
- **Problema encontrado:** algumas versões são "chronicled" (ex. patches de
  aniversário), nas quais o padrão normal de reruns é quebrado por decisão
  de design do jogo — tratadas separadamente no pipeline (ver seção
  `chronicled` em `configs/hyperparams.yaml`).

## Preparação dos dados

1. Remoção de registros futuros/incompletos (versões ainda não concluídas).
2. Construção do painel causal (Personagem × Versão) via cross-join
   controlado — sem duplicatas por construção.
3. Cálculo de 10 features causais, cada uma usando **apenas** histórico
   anterior à versão-alvo (há um teste automatizado, `verify_no_leakage`,
   que recalcula as features apagando todo o futuro e confirma que o
   resultado não muda).
4. Normalização: `StandardScaler` ajustado **somente** com as linhas de
   treino.
5. Separação treino / validação / teste **temporal** (nunca aleatória):
   treino ≤ versão 6.2, validação = 6.3–6.5, teste = 6.6–7.1. Um `assert`
   no código garante que não há sobreposição de versões entre os conjuntos.

**Como o vazamento de dados foi evitado:** split estritamente temporal,
scaler ajustado só no treino, e features causais testadas automaticamente
contra vazamento de informação futura.

## Baselines

Múltiplas baselines foram usadas para comparação:

- **Prevalência:** sempre prevê a taxa média de reruns observada no treino.
- **Recência:** quanto mais tempo sem rerun, maior a probabilidade prevista
  (regra heurística).
- **Razão de espera histórica:** heurística baseada no padrão histórico de
  espera do próprio personagem.
- **Perceptron linear** (`ProbabilisticPerceptron`, implementado em NumPy
  puro, com e sem calibração de Platt): usado como baseline avançada, já
  que é um classificador linear sem camada oculta.

## Representação dos dados

Cada par (Personagem, Versão-alvo) é transformado em um **vetor numérico de
10 dimensões**: versões/dias desde o último banner, média histórica de
espera, razão espera-histórica, indicador de raridade 5★, total de reruns
anteriores, idade do personagem no jogo, indicador de primeiro rerun,
subversão do ciclo e densidade de slots da versão. Não há dados de texto,
imagem ou áudio neste projeto — a "vetorização" é tabular, análoga a um
embedding no sentido de ser a representação numérica que o modelo consome.

## Arquitetura

- **Modelo principal (rede neural):** `MLPClassifier` do scikit-learn, com
  1 camada oculta de 8 neurônios e ativação ReLU, saída sigmoide (binária).
  Escolhida por ser uma arquitetura rasa adequada a um dataset tabular
  pequeno — captura interações não-lineares entre as features sem o risco
  de overfitting de uma rede mais profunda.
- **Baseline avançada:** perceptron probabilístico (1 camada, sem camada
  oculta) em duas variantes (sigmoide suavizado e Rosenblatt clássico
  calibrado).

## Funções utilizadas

- **Ativação oculta:** ReLU.
- **Ativação de saída:** sigmoide (classificação binária).
- **Função de perda:** Binary Cross-Entropy (log-loss).
- **Otimizador:** Adam (padrão do `MLPClassifier` do scikit-learn).
- **Regularização:** L2 (`alpha`), igual em espírito ao `l2_alpha` usado no
  perceptron.

## Treinamento

- Rede neural (MLP): até 500 iterações, com monitoramento da curva de
  perda (`reports/mlp_loss_curve.csv`).
- Perceptrons: até 300 épocas, com early stopping (paciência de 20 épocas)
  e calibração de Platt na validação.
- Validação cruzada *expanding-window*: a cada fold o conjunto de treino
  cresce uma versão, usando a cauda temporal do próprio treino para early
  stopping — simula o cenário real de prever "a próxima versão" sem nunca
  olhar o futuro.

## Resultados (conjunto de teste, versões 6.6–7.1)

| Modelo | PR-AUC | Brier Score | Log-Loss |
|---|---|---|---|
| Baseline — prevalência | 0.096 | 0.089 | 0.328 |
| Baseline — recência | 0.073 | 0.202 | 0.668 |
| Baseline — razão de espera histórica | 0.080 | 0.200 | 0.662 |
| Perceptron (sigmoide suavizado) | 0.085 | 0.089 | 0.325 |
| Perceptron (Rosenblatt calibrado) | 0.127 | 0.093 | 0.331 |
| **Rede neural (MLP)** | **0.168** | **0.087** | 0.329 |

PR-AUC foi priorizado como métrica principal por ser mais informativo que
acurácia em um problema com classe positiva rara (~9-13%): um modelo que
sempre prevê "não terá rerun" já acertaria a maioria das linhas sem
aprender nada útil. A rede neural supera todas as baselines e também o
perceptron linear, indicando que existem interações não-lineares entre as
features que o modelo linear não captura totalmente.

Métricas completas (incluindo validação, Hit-Rate@K e Precision@K por
raridade) em `reports/evaluation_summary.json`.

## Ferramentas

numpy, pandas, scikit-learn, pyyaml, joblib, matplotlib, seaborn, pyarrow.

## Etapas do pipeline

```
python main.py build      # painel + features (causal, sem vazamento)
python main.py train      # perceptron (baseline) + MLP (rede neural)
python main.py evaluate   # métricas, comparação, curva de calibração
python main.py predict    # ranking de reruns para o próximo patch
python main.py all        # roda tudo em sequência
```

Ou, de forma equivalente e célula a célula: `notebook_colab.ipynb`.

## Instruções de execução

```bash
pip install -r requirements.txt
python main.py all
```

## Limitações

Ver detalhamento na apresentação (seção "Limitações e questões éticas").
Em resumo: dataset pequeno e específico de um único jogo, fortemente
desbalanceado, e sem acesso aos fatores reais de decisão de negócio da
desenvolvedora — o protótipo é educacional, não uma ferramenta de previsão
comercial confiável.
