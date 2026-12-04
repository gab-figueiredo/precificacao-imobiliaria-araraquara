# Mapeamento Completo da Solução de Ciência de Dados e Machine Learning
## Projeto Integrador IV - UNIVESP (Polo Araraquara/SP)

Este documento consolida o mapeamento arquitetural, estrutural, técnico e analítico de toda a solução desenvolvida para a **precificação preditiva** e **segmentação espacial em submercados** do setor imobiliário residencial urbano de Araraquara/SP. A arquitetura foi projetada sob rigorosas práticas de Engenharia de Software (*Clean Code*, princípio *DRY*, modularização e tipagem) e Governança de Dados (arquitetura *Medallion*), operando **100% em Python puro**, integrando aprendizado supervisionado (**LightGBM Regressor**), aprendizado não supervisionado (**K-Means Clustering**), interface de linha de comando (**CLI**) e aplicação web interativa (**Streamlit**).

---

## 1. Visão Geral da Arquitetura em Camadas (Padrão Medallion)

O fluxo de dados e inteligência analítica está organizado em cinco camadas lógicas e físicas desacopladas, garantindo rastreabilidade, reprodutibilidade, prevenção contra vazamento de dados (*data leakage*) e auditoria completa de ponta a ponta:

```mermaid
flowchart TD
    subgraph Raw_Bronze ["1. Camada Raw (Bronze) - Coleta API Solr"]
        A1["API Borsari Imóveis (2.739 reg.)"] --> B1[("imoveis_borsari_raw.csv")]
        A2["API TeddeWork Imobiliária (2.845 reg.)"] --> B2[("imoveis_teddework_raw.csv")]
        A3["API Imobiliária São Paulo (2.129 reg.)"] --> B3[("imoveis_saopaulo_raw.csv")]
    end

    subgraph Processed_Silver ["2. Camada Processed (Silver) - Normalização & Escopo Residencial"]
        B1 --> C1[("imoveis_borsari_processed.parquet / .csv (1.903 reg.)")]
        B2 --> C2[("imoveis_teddework_processed.parquet / .csv (2.100 reg.)")]
        B3 --> C3[("imoveis_saopaulo_processed.parquet / .csv (1.576 reg.)")]
    end

    subgraph Canonical_Gold ["3. Camada Canonical (Gold) - Desduplicação Multi-Imobiliária"]
        C1 & C2 & C3 --> D["Motor de Clusterização Espacial (~11m) e Cadastral"]
        D --> E1[("imoveis_araraquara_canonical.parquet / .csv (4.457 imóveis únicos)")]
        D --> E2[("relatorio_duplicidades.csv (586 propriedades sobrepostas)")]
    end

    subgraph ML_Analytics ["4. Camada de Modelagem & Inteligência Analítica"]
        E1 --> F1["Engenharia de Features (20 variáveis) & ColumnTransformer"]
        F1 --> G1["Treino (3.565) / Teste Holdout (892) & 5-Fold Cross Validation"]
        G1 --> H1[("best_model.joblib - LightGBM Regressor")]
        G1 --> H2[("metrics.json & test_data.parquet")]

        E1 --> F2["Segmentação K-Means (k=4): Latitude, Longitude, Preço/m²"]
        F2 --> H3[("kmeans_model.joblib")]
        F2 --> H4[("imoveis_araraquara_clustered.parquet / .csv")]
    end

    subgraph Delivery_Interfaces ["5. Camada de Entrega & Aplicação"]
        H1 & H3 --> I1["CLI de Terminal - main.py"]
        H1 & H3 & H4 --> I2["Aplicação Web Interativa - app.py (Streamlit)"]
    end
```

---

## 2. Mapeamento de Arquivos e Estrutura de Diretórios

```text
pi_iv/
├── data/
│   ├── raw/                  # Camada Bronze: Dados brutos extraídos da API Solr (7.713 registros)
│   │   ├── imoveis_borsari_raw.csv                # 2.739 registros brutos
│   │   ├── imoveis_teddework_raw.csv              # 2.845 registros brutos
│   │   └── imoveis_saopaulo_raw.csv               # 2.129 registros brutos
│   ├── processed/            # Camada Silver: Escopo residencial urbano padronizado (5.579 registros)
│   │   ├── imoveis_borsari_processed.parquet      # (.csv) 1.903 imóveis residenciais válidos
│   │   ├── imoveis_teddework_processed.parquet    # (.csv) 2.100 imóveis residenciais válidos
│   │   └── imoveis_saopaulo_processed.parquet     # (.csv) 1.576 imóveis residenciais válidos
│   ├── canonical/            # Camada Gold: Base unificada sem duplicatas e base clusterizada (4.457 imóveis)
│   │   ├── imoveis_araraquara_canonical.parquet   # (.csv) 4.457 imóveis físicos únicos (3.399 Casas, 1.058 Aptos)
│   │   ├── imoveis_araraquara_clustered.parquet   # (.csv) Base canônica enriquecida com clusters K-Means
│   │   └── relatorio_duplicidades.csv             # 586 imóveis multi-anunciados e dispersão de preços
│   └── models/               # Artefatos persistidos de Machine Learning e Avaliação
│       ├── best_model.joblib                      # Pipeline completo do modelo campeão (LightGBM + Preprocessor)
│       ├── kmeans_model.joblib                    # Artefato K-Means, StandardScaler, perfis e centroides de bairros
│       ├── test_data.parquet                      # Conjunto de teste holdout isolado (892 amostras)
│       └── metrics.json                           # Resultados da validação cruzada e métricas de negócio
├── src/
│   ├── __init__.py           # Metadados e versão do pacote (v1.0.0)
│   ├── config.py             # Governança centralizada, catálogo AgencyConfig e caminhos Medallion
│   ├── pipeline.py           # Orquestrador programático das 6 etapas da esteira analítica
│   ├── extraction/
│   │   ├── __init__.py       # Exporta MicroSysScraper
│   │   └── client.py         # Cliente HTTP resiliente com paginação e backoff para API Solr MicroSys
│   ├── processing/
│   │   ├── __init__.py       # Exporta DataNormalizer e PropertyDeduplicator
│   │   ├── normalizer.py     # Parser geoespacial, limpeza cadastral e filtro residencial urbano
│   │   └── deduplication.py  # Desduplicação espacial/cadastral, imputação cruzada e cálculo de spreads
│   ├── features/
│   │   ├── __init__.py       # Exporta FeatureEngineer
│   │   └── engineer.py       # Fórmula de Haversine, razões estruturais e ColumnTransformer Scikit-Learn
│   └── modeling/
│       ├── __init__.py       # Exporta ModelTrainer, ModelEvaluator, PropertyPricePredictor, PropertyClusterer
│       ├── clustering.py     # Segmentação espacial-econômica K-Means (4 submercados)
│       ├── train.py          # Treinador comparativo 5-Fold CV (Ridge, Random Forest, LightGBM, XGBoost)
│       ├── evaluate.py       # Diagnóstico estatístico e acurácia em faixas comerciais (±10% e ±20%)
│       └── predict.py        # Motor de inferência pontual e estimativa de intervalo de mercado
├── .gitignore                # Regras de exclusão de ambientes virtuais, caches e arquivos temporários
├── app.py                    # Protótipo visual e simulador web interativo em Streamlit
├── main.py                   # Interface de Linha de Comando (CLI) com subcomandos modulares
├── MAPEAMENTO_PROJETO.md     # Documento de mapeamento completo da solução
├── README.md                 # Guia rápido de instalação, arquitetura e execução
└── requirements.txt          # Dependências do ecossistema científico e web em UTF-8
```

---

## 3. Descrição Técnica dos Módulos e Componentes

### 3.1. Governança e Configuração Centralizada ([`src/config.py`](src/config.py))
- **Responsabilidade**: Centralizar constantes geográficas, diretórios do Data Lake local, payloads Solr e credenciais públicas de cabeçalho HTTP, eliminando *magic numbers* e caminhos hardcoded.
- **Componentes Principais**:
  - `AgencyConfig` (`@dataclass`): Encapsula a configuração de cada imobiliária (`key`, `name`, `api_url`, `referer`, caminhos `raw_path`, `processed_parquet_path` e `processed_csv_path`).
  - `AGENCIES`: Catálogo ativo com as três principais imobiliárias locais que operam sob o MicroSys CRM:
    1. **Borsari Imóveis** (`borsariimoveis.com.br/api/service/consult`)
    2. **TeddeWork Imobiliária** (`twimobiliaria.com.br/api/service/consult`)
    3. **Imobiliária São Paulo** (`imobsaopaulo.com.br/api/service/consult`)
  - **Marco Zero Urbano**: Praça Pedro de Toledo (`CENTRO_ARARAQUARA_LAT = -21.7944`, `CENTRO_ARARAQUARA_LON = -48.1764`).
  - **Regras de Escopo**: `RESIDENTIAL_CATEGORIES = ["Casas", "Apartamentos"]` e `MIN_VALID_AREA = 15.0` $\text{m}^2$.

### 3.2. Extração Unificada via API ([`src/extraction/client.py`](src/extraction/client.py))
- **Responsabilidade**: Realizar a coleta automatizada dos anúncios diretamente dos endpoints JSON/Solr das imobiliárias.
- **Classe [`MicroSysScraper`](src/extraction/client.py#L20-L137)**:
  - Consulta inicial (`get_total_records`) com `numRows=1` para identificar a totalidade de registros disponíveis (`numFound`).
  - Paginação em lotes (`batch_size=100`) com controle de taxa de requisição (`delay_seconds=0.8`).
  - Tolerância a falhas com até 3 tentativas (`max_retries=3`) e *backoff* progressivo (`1.5 * tentativa` segundos).
  - Cache inteligente em disco: evita requisições desnecessárias se o arquivo bruto já existir, a menos que `force_reload=True` (`--force`) seja acionado.
  - Rastreabilidade: injeta `origem_imobiliaria` e timestamp ISO-8601 `data_extracao_utc`.

### 3.3. Normalização e Padronização de Schema ([`src/processing/normalizer.py`](src/processing/normalizer.py))
- **Responsabilidade**: Converter o schema bruto heterogêneo do Solr para o schema analítico padronizado da camada *Processed* (Silver).
- **Classe [`DataNormalizer`](src/processing/normalizer.py#L29-L131) e [`parse_coordenadas`](src/processing/normalizer.py#L14-L27)**:
  - Filtra exclusivamente categorias residenciais urbanas (`Casas` e `Apartamentos`).
  - Mapeia atributos físicos do CRM:
    - `prop_char_95` $\rightarrow$ Área útil/privativa (`area_m2`), com fallback automático para `prop_char_2` (área total/terreno).
    - `prop_char_2` $\rightarrow$ `area_terreno_m2`.
    - `totalRooms` $\rightarrow$ `quartos`, `totalGarages` $\rightarrow$ `garagens`, `prop_char_5` $\rightarrow$ `banheiros` (mediana/default `1.0`).
    - `valCondominium` $\rightarrow$ `valor_condominio`, `valMonthIptu` $\rightarrow$ `valor_iptu`, `valSales` $\rightarrow$ `preco_anunciado`.
  - Valida coordenadas geográficas dentro do bounding box regional (`-25.0 <= lat <= -19.0` e `-53.0 <= lon <= -44.0`).
  - Aplica regras de sanidade (`preco_anunciado > 0`, `area_m2 >= 15.0`, `bairro` não nulo) e padronização textual (`Title Case`).
  - Persistência dupla: `.parquet` (leitura colunar rápida e preservação de tipos) e `.csv` (inspeção humana).

### 3.4. Motor de Desduplicação e Consolidação de Mercado ([`src/processing/deduplication.py`](src/processing/deduplication.py))
- **Responsabilidade**: Identificar um mesmo imóvel físico anunciado simultaneamente em múltiplas imobiliárias (ou repetido na mesma carteira), consolidando uma única entrada na camada *Canonical* (Gold) sem perder a riqueza estatística das variações de preço.
- **Classe [`PropertyDeduplicator`](src/processing/deduplication.py#L23-L208)**:
  - **Chave Espacial (`GEO_`)**: Arredondamento de latitude e longitude para 4 casas decimais ($\approx 11$ metros de resolução espacial) + `tipo` + `area_m2` (1 casa decimal) + `quartos`.
  - **Chave Cadastral de Contingência (`ATTR_`)**: Para imóveis sem GPS, agrupa por `bairro` + `condominio` + `tipo` + `area_m2` + `quartos` + `banheiros` + `garagens`.
  - **Consolidação Estatística de Preços**: Calcula para cada propriedade `id_canonico` (`PROP_000001` a `PROP_004457`):
    - `preco_mediana` (definido como variável-alvo padrão para regressão por sua robustez a outliers de anúncios desatualizados);
    - `preco_medio`, `preco_min`, `preco_max`;
    - `preco_spread_pct`: dispersão percentual dada por:
      $$\text{Spread (\%)} = \frac{\text{Preço}_{\text{máx}} - \text{Preço}_{\text{mín}}}{\text{Preço}_{\text{mediana}}} \times 100$$
  - **Imputação Cruzada (*Cross-Agency Imputation*)**: Recupera coordenadas de GPS, valor de condomínio, IPTU e área de terreno quando informados por uma imobiliária e omitidos por outra para o mesmo imóvel.

### 3.5. Engenharia de Features e Pré-Processamento ([`src/features/engineer.py`](src/features/engineer.py))
- **Responsabilidade**: Enriquecer a matriz de atributos com variáveis geoespaciais, razões de densidade construtiva e construir o pipeline de transformação do Scikit-Learn.
- **Classe [`FeatureEngineer`](src/features/engineer.py#L40-L154) (20 Features Totais)**:
  - **13 Variáveis Numéricas (`num_cols`)**:
    - Originais: `area_m2`, `area_terreno_m2`, `quartos`, `banheiros`, `garagens`, `valor_condominio`, `valor_iptu`.
    - Geoespacial: `dist_centro_km` — distância geodésica em quilômetros até a Praça Pedro de Toledo via fórmula de Haversine vetorizada ([`calcular_distancia_haversine`](src/features/engineer.py#L18-L37)).
    - Razões Estruturais: `area_por_quarto`, `banheiros_por_quarto`, `garagens_por_quarto`.
    - Encargos Consolidados: `encargo_total` ($\text{condomínio} + \text{IPTU}$) e `encargo_por_m2`.
  - **3 Variáveis Categóricas (`cat_cols`)**: `tipo`, `subtipo`, `bairro`.
  - **4 Variáveis Binárias (`bin_cols`)**: `tem_garagem`, `tem_condominio`, `tem_iptu`, `tem_geoloc`.
  - **Arquitetura do `ColumnTransformer` (`build_preprocessor`)**:
    - Pipeline Numérico: `SimpleImputer(strategy="median")` + `RobustScaler()` (escalonamento baseado no intervalo interquartil, imune a imóveis de altíssimo padrão).
    - Pipeline Categórico: `SimpleImputer(strategy="constant", fill_value="Outros")` + `OneHotEncoder(handle_unknown="ignore", sparse_output=False)`.
    - Pipeline Binário: `SimpleImputer(strategy="constant", fill_value=0)`.

### 3.6. Segmentação em Submercados via K-Means ([`src/modeling/clustering.py`](src/modeling/clustering.py))
- **Responsabilidade**: Identificar zonas de valor e submercados urbanos homogêneos em Araraquara por aprendizado não supervisionado.
- **Classe [`PropertyClusterer`](src/modeling/clustering.py#L29-L229)**:
  - Higieniza coordenadas fora do perímetro municipal (`lat` fora de `[-22.1, -21.5]` ou `lon` fora de `[-48.5, -47.8]`) e imputa ausências pelo **centroide mediano histórico de cada bairro** (`bairro_coords`).
  - Aplica `StandardScaler` + `KMeans(n_clusters=4, random_state=42, n_init=10)` sobre a tríade `["latitude", "longitude", "preco_por_m2"]`.
  - Ordena os clusters pelo valor médio do metro quadrado e gera rotulação semântica automática, persistindo o modelo e os perfis regionais em [`kmeans_model.joblib`](data/models/kmeans_model.joblib).

### 3.7. Treinamento Supervisionado e Seleção de Modelos ([`src/modeling/train.py`](src/modeling/train.py))
- **Responsabilidade**: Treinar, validar e selecionar o melhor modelo de regressão para estimativa do valor de mercado (`preco_mediana`).
- **Classe [`ModelTrainer`](src/modeling/train.py#L29-L170)**:
  - Divisão reprodutível (`random_state=42`): **80% treino (3.565 imóveis)** e **20% teste holdout (892 imóveis)**.
  - Uso de `TransformedTargetRegressor(func=np.log1p, inverse_func=np.expm1)` acoplado ao `Pipeline` para corrigir a assimetria positiva típica de preços imobiliários:
    $$y_{\text{treino}} = \ln(1 + y), \quad \hat{y}_{\text{real}} = \exp(\hat{y}_{\text{log}}) - 1$$
  - Avaliação via **5-Fold Cross Validation** (`KFold(n_splits=5, shuffle=True, random_state=42)`) de 4 algoritmos:
    1. **Ridge Regression (Baseline)**: `alpha=10.0`
    2. **Random Forest Regressor**: `n_estimators=150, max_depth=18, min_samples_split=4`
    3. **LightGBM Regressor**: `n_estimators=250, learning_rate=0.05, num_leaves=31`
    4. **XGBoost Regressor**: `n_estimators=250, learning_rate=0.05, max_depth=6`

### 3.8. Avaliação Estatística e Inferência ([`src/modeling/evaluate.py`](src/modeling/evaluate.py) e [`src/modeling/predict.py`](src/modeling/predict.py))
- **[`ModelEvaluator`](src/modeling/evaluate.py#L22-L92)**: Avalia o modelo campeão no conjunto de teste holdout (`test_data.parquet`), reportando $R^2$, RMSE, MAE, MedAE, MAPE e proporção de acertos dentro das margens de negociação de $\pm 10\%$ e $\pm 20\%$.
- **[`PropertyPricePredictor`](src/modeling/predict.py#L16-L97)**: Recebe os atributos de um novo imóvel, executa a engenharia de features em tempo real e retorna o valor estimado (`preco_estimado`), a faixa comercial sugerida ($\pm 10\%$) e o valor estimado por $\text{m}^2$.

### 3.9. Interfaces de Entrega ([`main.py`](main.py), [`src/pipeline.py`](src/pipeline.py) e [`app.py`](app.py))
- **Orquestrador e CLI (`src/pipeline.py` & `main.py`)**: Permite acionar toda a esteira (`run-all`) ou qualquer etapa isoladamente via terminal (`extract`, `process`, `deduplicate`, `cluster`, `train`, `evaluate`, `predict`).
- **Aplicação Web Interativa (`app.py`)**: Desenvolvida em Streamlit com cache de recursos (`@st.cache_resource` e `@st.cache_data`), integrando o preditor **LightGBM** e o segmentador **K-Means** em um painel executivo com mapa interativo e comparativo direto entre o imóvel avaliado e a média do seu submercado regional.

---

## 4. Dicionário de Dados da Camada Canônica e Clusterizada

A base final [`imoveis_araraquara_clustered.parquet`](data/canonical/imoveis_araraquara_clustered.parquet) contém **4.457 linhas** e **26 colunas** estruturadas:

| Coluna | Tipo | Camada de Origem | Descrição Técnica |
| :--- | :---: | :---: | :--- |
| `id_canonico` | `string` | Canonical | Identificador único do imóvel físico (`PROP_000001` a `PROP_004457`). |
| `tipo` | `string` | Processed | Categoria residencial: `Casas` (3.399) ou `Apartamentos` (1.058). |
| `subtipo` | `string` | Processed | Tipologia específica (`Padrão`, `Sobrado`, `Condomínio`, `Cobertura`, etc.). |
| `bairro` | `string` | Processed | Bairro ou loteamento padronizado em Araraquara (513 denominações). |
| `condominio` | `string` | Processed | Nome do edifício ou condomínio fechado (quando aplicável). |
| `preco_anunciado` | `float64` | Canonical | Preço de venda consolidado (igual à mediana entre anúncios do imóvel). |
| `preco_mediana` | `float64` | Canonical | Mediana dos preços anunciados para o mesmo imóvel (Target oficial de ML). |
| `preco_medio` | `float64` | Canonical | Média aritmética simples dos preços anunciados para a propriedade. |
| `preco_min` | `float64` | Canonical | Menor preço de oferta encontrado entre as imobiliárias para o imóvel. |
| `preco_max` | `float64` | Canonical | Maior preço de oferta encontrado entre as imobiliárias para o imóvel. |
| `preco_spread_pct` | `float64` | Canonical | Dispersão percentual entre o maior e o menor preço em relação à mediana. |
| `valor_condominio` | `float64` | Canonical | Taxa condominial mensal em R$ (consolidada por imputação cruzada). |
| `valor_iptu` | `float64` | Canonical | Valor mensal do IPTU em R$ (consolidado por imputação cruzada). |
| `area_m2` | `float64` | Canonical | Área útil/privativa construída em $\text{m}^2$ ($\ge 15,0\text{ m}^2$). |
| `area_terreno_m2` | `float64` | Canonical | Área total do terreno em $\text{m}^2$. |
| `quartos` | `float64` | Canonical | Quantidade de dormitórios. |
| `banheiros` | `float64` | Canonical | Quantidade de banheiros. |
| `garagens` | `float64` | Canonical | Quantidade de vagas de garagem. |
| `latitude` | `float64` | Clustered | Latitude validada ou imputada pelo centroide mediano do bairro. |
| `longitude` | `float64` | Clustered | Longitude validada ou imputada pelo centroide mediano do bairro. |
| `qtd_anuncios` | `int64` | Canonical | Número total de anúncios unificados para esta propriedade física. |
| `qtd_imobiliarias` | `int64` | Canonical | Número de imobiliárias distintas que ofertam este mesmo imóvel (1 a 3). |
| `imobiliarias` | `string` | Canonical | Lista separada por `;` das imobiliárias anunciantes. |
| `preco_por_m2` | `float64` | Clustered | Razão `preco_mediana / area_m2` (em $\text{R\$}/\text{m}^2$). |
| `cluster` | `int32` | Clustered | Código numérico do submercado atribuído pelo K-Means (`0`, `1`, `2` ou `3`). |
| `cluster_nome` | `string` | Clustered | Rótulo semântico da zona de valor (ex.: `Zona Nobre / Alto Padrão`). |

---

## 5. Resultados Empíricos do Estudo de Mercado e Desduplicação

### 5.1. Funil de Dados e Sobreposição Cadastral

| Etapa / Indicador | Volume / Resultado | Detalhamento por Fonte / Escopo |
| :--- | :--- | :--- |
| **1. Anúncios Brutos Coletados (`raw`)** | **7.713 registros** | Borsari: 2.739 \| TeddeWork: 2.845 \| São Paulo: 2.129 |
| **2. Escopo Residencial Válido (`processed`)** | **5.579 registros** | Borsari: 1.903 \| TeddeWork: 2.100 \| São Paulo: 1.576 (72,3% do bruto) |
| **3. Imóveis Físicos Únicos (`canonical`)** | **4.457 imóveis** | Casas: 3.399 (76,3%) \| Apartamentos: 1.058 (23,7%) |
| **4. Anúncios Redundantes Eliminados** | **1.122 anúncios** | Redução de 20,1% de sobreposição sobre a base residencial |
| **5. Propriedades com Múltiplos Anúncios** | **586 imóveis** | 13,15% dos imóveis físicos possuem 2 ou mais anúncios ativos |
| **6. Dispersão Média de Preço (`preco_spread_pct`)** | **14,14%** | Desvio-padrão de 15,60% entre ofertas divergentes do mesmo imóvel |
| **7. Divergência Máxima Observada** | **100,00%** | Diferença de até R$ 1.115.000,00 para a mesma propriedade física |

#### Casos Reais Emblemáticos Documentados em [`relatorio_duplicidades.csv`](data/canonical/relatorio_duplicidades.csv)
1. **`PROP_000813` — Apartamento no Centro (181,28 $\text{m}^2$, 3 quartos)**:
   - Oferta na **Borsari Imóveis**: **R$ 585.000,00**
   - Oferta na **TeddeWork Imobiliária**: **R$ 1.700.000,00**
   - **Análise**: Spread de **97,59%** (diferença absoluta de R$ 1,115 milhão). Consolidado pela mediana em **R$ 1.142.500,00**.
2. **`PROP_001200` — Apartamento no Jardim Europa / Vila Xavier (53,19 $\text{m}^2$, 2 quartos)**:
   - Oferta na **Imobiliária São Paulo**: **R$ 135.000,00** e **R$ 150.000,00**
   - Oferta na **Borsari Imóveis**: **R$ 265.000,00**
   - **Análise**: Spread de **86,67%**, consolidado pela mediana em **R$ 150.000,00**.

---

### 5.2. Zonas de Valor e Submercados Identificados via K-Means

A clusterização espacial-econômica segmentou os **4.457 imóveis canônicos** de Araraquara em 4 submercados urbanos distintos:

| ID | Nome do Submercado | Qtd. Imóveis (%) | Preço Médio / $\text{m}^2$ | Preço Mediano / $\text{m}^2$ | Bairros Representativos |
| :---: | :--- | :---: | :---: | :---: | :--- |
| **Cluster 2** | **Zona Nobre / Alto Padrão** | 587 (13,2%) | **R$ 6.674,74** | R$ 6.136,36 | Centro Nobre, Vila Harmonia, Quinta das Laranjeiras, Damha |
| **Cluster 1** | **Zona Intermediária Superior / Oeste** | 1.449 (32,5%) | **R$ 2.364,60** | R$ 2.307,69 | Vila Harmonia expandida, Jardim Universal, Jardim Primavera |
| **Cluster 0** | **Zona Central / Média Densidade** | 1.504 (33,7%) | **R$ 1.877,52** | R$ 1.818,18 | Centro tradicional, Vila Xavier, Carmo |
| **Cluster 3** | **Zona Leste / Periférica Econômica** | 917 (20,6%) | **R$ 1.847,58** | R$ 1.764,71 | Jardim Imperador, Selmi Dei, Jardim América |

---

## 6. Desempenho dos Modelos de Machine Learning

Os quatro candidatos foram avaliados com validação cruzada de 5 pastas no conjunto de treinamento (**3.565 imóveis**) e testados no conjunto *holdout* isolado (**892 imóveis**), conforme registrado em [`metrics.json`](data/models/metrics.json):

| Modelo Avaliado | CV $R^2$ Médio ($\pm$ DP) | Teste $R^2$ | Teste RMSE (R$) | Teste MAE (R$) | Teste MAPE |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Ridge Regression (Baseline)** | $0,0255 \pm 0,8825$ | $0,6162$ | R$ 436.848,54 | R$ 207.841,70 | $29,02\%$ |
| **Random Forest Regressor** | $0,7218 \pm 0,0763$ | $0,7484$ | R$ 353.723,42 | R$ 174.500,71 | $24,48\%$ |
| **XGBoost Regressor** | $0,7398 \pm 0,0676$ | $0,7497$ | R$ 352.766,17 | R$ 171.954,88 | $24,27\%$ |
| **LightGBM Regressor (Campeão)** | **$0,7332 \pm 0,0669$** | **$0,7623$** | **R$ 343.767,80** | **R$ 171.445,36** | **$24,19\%$** |

### Indicadores Detalhados de Negócio (LightGBM no Holdout de 892 Imóveis)
- **Coeficiente de Determinação ($R^2$)**: **0,7623** — explica **76,23%** da variância de preços do mercado residencial urbano de Araraquara.
- **Erro Mediano Absoluto (MedAE)**: **R$ 79.744,92** — metade das predições apresenta desvio absoluto inferior a R$ 80 mil.
- **Erro Médio Absoluto (MAE)**: **R$ 171.445,36**.
- **Raiz do Erro Quadrático Médio (RMSE)**: **R$ 343.767,80**.
- **Erro Percentual Médio Absoluto (MAPE)**: **24,19%**.
- **Acurácia na Faixa Estrita ($\le 10\%$ de desvio)**: **30,27%** dos imóveis de teste.
- **Acurácia na Faixa Comercial ($\le 20\%$ de desvio)**: **55,16%** dos imóveis de teste.

---

## 7. Guia Prático de Operação (CLI & Aplicação Web)

Todos os comandos abaixo devem ser executados a partir do diretório `pi_iv/`:

```bash
# 1. Executar a esteira completa ponta a ponta (Extração -> Normalização -> Desduplicação -> Clusterização -> Treino -> Avaliação)
python main.py run-all

# 2. Extração via API Solr (todas as imobiliárias ou individual, com opção --force para recarregar da web)
python main.py extract --agency all
python main.py extract --agency borsari
python main.py extract --agency teddework
python main.py extract --agency saopaulo

# 3. Normalização e padronização para a camada Processed (Silver)
python main.py process --agency all

# 4. Desduplicação espacial/cadastral e geração da camada Canonical (Gold) + Relatório de Duplicidades
python main.py deduplicate

# 5. Segmentação espacial-econômica via K-Means (4 submercados)
python main.py cluster

# 6. Treinamento comparativo com 5-Fold CV e persistência do melhor modelo
python main.py train

# 7. Avaliação detalhada no conjunto de teste holdout
python main.py evaluate

# 8. Inferência pontual de valor de mercado via terminal
python main.py predict --tipo "Apartamentos" --area 68.5 --bairro "Centro" --quartos 2 --banheiros 2 --garagens 1 --condominio 350 --iptu 45

# 9. Iniciar o Protótipo Visual Interativo (Interface Web Streamlit)
streamlit run app.py
```

---

## 8. Matriz de Status dos Entregáveis do Projeto Integrador IV

| Componente / Entregável | Arquivo Principal | Status | Resumo Técnico |
| :--- | :--- | :---: | :--- |
| **Governança & Configuração** | [`src/config.py`](src/config.py) | Concluído | Arquitetura Medallion, catálogo tipado `AgencyConfig` e constantes geográficas. |
| **Extração Unificada (DRY)** | [`src/extraction/client.py`](src/extraction/client.py) | Concluído | Coleta de 7.713 anúncios brutos via API Solr com paginação e *retries*. |
| **Normalização & Limpeza** | [`src/processing/normalizer.py`](src/processing/normalizer.py) | Concluído | Filtragem de 5.579 imóveis residenciais válidos e gravação Parquet/CSV. |
| **Motor de Desduplicação** | [`src/processing/deduplication.py`](src/processing/deduplication.py) | Concluído | Consolidação de 4.457 imóveis únicos e imputação cruzada entre imobiliárias. |
| **Estudo de Divergências** | [`relatorio_duplicidades.csv`](data/canonical/relatorio_duplicidades.csv) | Concluído | Mapeamento de 586 propriedades multi-anunciadas (spread médio de 14,14%). |
| **Engenharia de Features** | [`src/features/engineer.py`](src/features/engineer.py) | Concluído | 20 variáveis preditivas, distância Haversine ao centro e `ColumnTransformer`. |
| **Segmentação K-Means** | [`src/modeling/clustering.py`](src/modeling/clustering.py) | Concluído | Zoneamento de Araraquara em 4 submercados imobiliários (`kmeans_model.joblib`). |
| **Modelagem Supervisionada** | [`src/modeling/train.py`](src/modeling/train.py) | Concluído | Comparação 5-Fold CV de 4 algoritmos; seleção do LightGBM ($R^2 = 0,7623$). |
| **Avaliação & Inferência** | [`evaluate.py`](src/modeling/evaluate.py) / [`predict.py`](src/modeling/predict.py) | Concluído | Métricas de negócio (`metrics.json`) e estimador pontual com faixa de $\pm 10\%$. |
| **Orquestrador & CLI** | [`src/pipeline.py`](src/pipeline.py) / [`main.py`](main.py) | Concluído | Execução modular ou ponta a ponta por linha de comando. |
| **Aplicação Web Streamlit** | [`app.py`](app.py) | Concluído | Simulador interativo de preços, diagnóstico de submercado e mapa geográfico. |
| **Documentação Técnica** | [`MAPEAMENTO_PROJETO.md`](MAPEAMENTO_PROJETO.md) / [`README.md`](README.md) | Concluído | Documentação arquitetural, dicionário de dados e instruções operacionais. |
