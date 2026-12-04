# Projeto Integrador IV - UNIVESP
## Solução de Ciência de Dados e Machine Learning para Precificação Preditiva Imobiliária em Araraquara/SP

Este projeto desenvolve uma solução completa, modular e orientada a boas práticas de Engenharia de Software e Governança de Dados para a coleta, tratamento cadastral/geoespacial e precificação preditiva do mercado imobiliário residencial urbano do município de Araraquara/SP.

---

## Arquitetura da Solução

O projeto adota uma arquitetura em camadas orientada ao padrão **Medallion**, estruturada 100% em Python puro (eliminando scripts legados e dependência operacional de Jupyter Notebooks):

```text
pi_iv/
├── data/
│   ├── raw/                  # Camada Bronze: Arquivos brutos preservados da API Solr (7.713 registros)
│   │   ├── imoveis_borsari_raw.csv
│   │   ├── imoveis_teddework_raw.csv
│   │   └── imoveis_saopaulo_raw.csv
│   ├── processed/            # Camada Silver: Dados limpos e padronizados no escopo residencial (5.579 registros)
│   │   ├── imoveis_borsari_processed.parquet (.csv)
│   │   ├── imoveis_teddework_processed.parquet (.csv)
│   │   └── imoveis_saopaulo_processed.parquet (.csv)
│   ├── canonical/            # Camada Gold: Base canônica desduplicada e clusterizada (4.457 imóveis únicos)
│   │   ├── imoveis_araraquara_canonical.parquet (.csv)
│   │   ├── imoveis_araraquara_clustered.parquet (.csv)
│   │   └── relatorio_duplicidades.csv # Relatório empírico de discrepâncias de mercado (586 propriedades)
│   └── models/               # Modelos serializados, dados de teste e métricas
│       ├── best_model.joblib
│       ├── kmeans_model.joblib
│       ├── test_data.parquet
│       └── metrics.json
├── src/
│   ├── __init__.py           # Metadados do pacote (v1.0.0)
│   ├── config.py             # Configurações globais, catálogo de imobiliárias e constantes
│   ├── extraction/           # Camada de Coleta DRY via API
│   │   ├── __init__.py
│   │   └── client.py         # Cliente genérico e resiliente MicroSys CRM (Solr API)
│   ├── processing/           # Normalização e Desduplicação
│   │   ├── __init__.py
│   │   ├── normalizer.py     # Parser de coordenadas e mapeamento de atributos
│   │   └── deduplication.py  # Clusterização espacial-cadastral e consolidação de preços
│   ├── features/             # Engenharia de Atributos
│   │   ├── __init__.py
│   │   └── engineer.py       # Distância geodésica ao centro, razões físicas e ColumnTransformer
│   ├── modeling/             # Machine Learning Supervisionado e Não Supervisionado
│   │   ├── __init__.py
│   │   ├── clustering.py     # Segmentação K-Means (4 submercados urbanos)
│   │   ├── train.py          # Treinamento com 5-Fold CV (Ridge, RF, LightGBM, XGBoost)
│   │   ├── evaluate.py       # Avaliação detalhada de métricas imobiliárias (R², RMSE, MAE, MAPE)
│   │   └── predict.py        # Módulo de inferência e precificação pontual
│   └── pipeline.py           # Orquestrador programático da esteira
├── app.py                    # Protótipo visual e simulador web interativo (Streamlit)
├── main.py                   # Interface de Linha de Comando (CLI)
├── MAPEAMENTO_PROJETO.md     # Mapeamento arquitetural, técnico e dicionário de dados completo
├── requirements.txt          # Dependências do projeto
└── README.md
```

---

## Tratamento de Imóveis Sobrepostos e Discrepâncias de Preço

As três imobiliárias mapeadas (**Borsari Imóveis**, **TeddeWork Imobiliária** e **Imobiliária São Paulo**) utilizam o mesmo CRM comercial (**MicroSys**). Como consequência, uma parcela relevante das casas e apartamentos encontra-se anunciada em mais de uma ou em todas as empresas.

### O Desafio
- Em mais de **70% dos casos multi-anunciados**, os preços pedidos **não são idênticos** (apresentando uma dispersão média de **14,14%**, chegando a mais de **80%** de diferença entre anúncios do mesmo imóvel).
- Eliminar duplicidades cegamente (`drop_duplicates`) descartaria a informação empírica de mercado ou escolheria uma imobiliária com margem distorcida.
- Manter duplicidades quebraria a integridade do Machine Learning (*data leakage* entre treino e teste, alvos contraditórios para os mesmos atributos e sobreponderação de imóveis difíceis de vender).

### A Solução Implementada
1. **Clusterização Espacial e Cadastral de Alta Resolução**:
   - Georreferenciamento com arredondamento em 4 casas decimais ($\approx 11$ metros) + Tipo de Imóvel + Metragem Útil + Quantidade de Quartos.
   - Correspondência cadastral de reserva para registros sem GPS (Bairro + Tipo + Metragem + Cômodos + Vagas).
2. **Consolidação Estatística de Preços**:
   - Atribuição de um identificador unificado `id_canonico` (total de 4.457 imóveis únicos).
   - Cálculo de: `preco_mediana` (alvo primário resiliente a outliers), `preco_medio`, `preco_min`, `preco_max`, `preco_spread_pct` e mapeamento das imobiliárias concorrentes.
3. **Imputação Cruzada de Atributos**:
   - Quando uma imobiliária não possui valor de IPTU, condomínio ou coordenadas e outra possui para a mesma propriedade, os dados válidos são integrados.
4. **Relatório Analítico de Mercado**:
   - Exportação automática de `data/canonical/relatorio_duplicidades.csv` para análise acadêmica da dispersão de preços.

---

## Como Executar

### 1. Instalação do Ambiente
```bash
pip install -r requirements.txt
```

### 2. Executar o Pipeline Completo (Ponta a Ponta)
```bash
python main.py run-all
```

### 3. Execução Modular via CLI

- **Extração via API (DRY):**
  ```bash
  python main.py extract --agency all    # Ou: borsari, teddework, saopaulo
  ```
- **Normalização de Schema:**
  ```bash
  python main.py process
  ```
- **Desduplicação Espacial e Base Canônica:**
  ```bash
  python main.py deduplicate
  ```
- **Clusterização K-Means e Zonas de Valor:**
  ```bash
  python main.py cluster
  ```
- **Treinamento e Validação Cruzada (5-Fold CV):**
  ```bash
  python main.py train
  ```
- **Avaliação no Conjunto de Teste:**
  ```bash
  python main.py evaluate
  ```
- **Inferência / Estimativa de Preço via CLI:**
  ```bash
  python main.py predict --tipo "Apartamentos" --area 68.5 --bairro "Centro" --quartos 2 --banheiros 2 --garagens 1 --condominio 350 --iptu 45
  ```
- **Protótipo Visual Interativo (Streamlit Web App):**
  ```bash
  streamlit run app.py
  ```

---


## Resultados dos Modelos Preditivos

A esteira compara automaticamente 4 famílias de algoritmos sob validação cruzada 5-Fold e conjunto de teste *holdout* (20% dos dados canônicos):

| Modelo | CV R² Médio | Teste R² | Teste MAE (R$) | Teste MAPE |
| :--- | :---: | :---: | :---: | :---: |
| **Ridge Regression (Baseline)** | 0.0255 | 0.6162 | R$ 207.841,70 | 29.02% |
| **Random Forest** | 0.7218 | 0.7484 | R$ 174.500,71 | 24.48% |
| **XGBoost** | 0.7398 | 0.7497 | R$ 171.954,88 | 24.27% |
| **LightGBM (Campeão)** | **0.7332** | **0.7623** | **R$ 171.445,36** | **24.19%** |

### Métricas de Negócio Imobiliário (Modelo Campeão - LightGBM)
- **R²**: 0.7623 (76,2% da variância de preços explicada pelas features)
- **MAE**: R$ 171.445,36
- **MedAE (Erro Mediano Absoluto)**: R$ 79.744,92
- **MAPE**: 24.19%
- **Acurácia em faixa comercial $\le 20\%$**: 55,16% das propriedades
