import sys
from pathlib import Path

# Adiciona a raiz ao path para importação limpa dos módulos de src
BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

import folium
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from streamlit_folium import st_folium

from src.config import (
    BEST_MODEL_PATH,
    CANONICAL_CLUSTERED_PATH,
    CANONICAL_PARQUET_PATH,
    CENTRO_ARARAQUARA_LAT,
    CENTRO_ARARAQUARA_LON,
    KMEANS_MODEL_PATH,
    METRICS_PATH,
)
from src.modeling.clustering import PropertyClusterer
from src.modeling.predict import PropertyPricePredictor

# Configuração da Página Streamlit
st.set_page_config(
    page_title="Precificação Preditiva Imobiliária - Araraquara/SP",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Estilização CSS Personalizada
st.markdown(
    """
    <style>
    .stApp {
        background-color: #FFFFFF !important;
    }
    header[data-testid="stHeader"] {
        background-color: transparent !important;
        pointer-events: none;
    }
    header[data-testid="stHeader"] [data-testid="stToolbar"],
    header[data-testid="stHeader"] [data-testid="stExpandSidebarButton"],
    header[data-testid="stHeader"] button {
        pointer-events: auto !important;
    }
    [data-testid="stMainBlockContainer"],
    .block-container {
        padding-top: 0.75rem !important;
    }
    section[data-testid="stSidebar"] {
        background: #F1F5F9 !important;
        border-right: 1px solid #E2E8F0;
        overflow: visible !important;
    }
    section[data-testid="stSidebar"] > div {
        overflow: visible !important;
    }
    .st-key-sidebar_card {
        background: linear-gradient(180deg, #0F172A 0%, #0369A1 100%) !important;
        border: 1px solid rgba(15, 23, 42, 0.18) !important;
        border-radius: 14px !important;
        box-shadow: 0 8px 20px rgba(15, 23, 42, 0.14);
    }
    .st-key-sidebar_card label p,
    .st-key-sidebar_card [data-testid="stTooltipHoverTarget"] svg,
    .st-key-sidebar_card details summary p,
    .st-key-sidebar_card details summary svg {
        color: #FFFFFF !important;
    }
    .st-key-sidebar_card details {
        border: 1px solid rgba(255, 255, 255, 0.25) !important;
        border-radius: 8px;
        background: rgba(15, 23, 42, 0.25);
    }
    .st-key-sidebar_card [data-testid="stMarkdown"],
    .st-key-sidebar_card [data-testid="stMarkdownContainer"] {
        overflow: visible !important;
    }
    .sidebar-card-title {
        background: rgba(255, 255, 255, 0.10);
        border: 1px solid rgba(255, 255, 255, 0.16);
        border-radius: 10px;
        color: #FFFFFF;
        font-size: 1.12rem;
        font-weight: 700;
        letter-spacing: -0.01em;
        padding: 0.7rem 0.95rem;
        margin: -0.6rem -0.6rem 0.9rem -0.6rem;
        text-align: center;
    }
    .sidebar-legend {
        font-size: 0.76rem;
        color: #000000;
        line-height: 1.4;
        margin-top: -0.65rem;
        padding: 0 0.25rem;
        text-align: center;
    }
    [data-testid="stSidebarCollapseButton"] {
        position: absolute !important;
        top: 50vh !important;
        right: -28px !important;
        transform: translateY(-50%) !important;
        z-index: 999999 !important;
        opacity: 1 !important;
        visibility: visible !important;
        display: flex !important;
    }
    [data-testid="stSidebarCollapseButton"] button,
    [data-testid="stExpandSidebarButton"] {
        background: linear-gradient(90deg, #E2E8F0 0%, #F8FAFC 100%) !important;
        border: 1px solid #CBD5E1 !important;
        border-left: none !important;
        border-radius: 0 8px 8px 0 !important;
        width: 28px !important;
        height: 64px !important;
        min-height: 64px !important;
        padding: 0 !important;
        display: flex !important;
        align-items: center !important;
        justify-content: center !important;
        box-shadow: 2px 0 8px rgba(15, 23, 42, 0.12) !important;
        opacity: 1 !important;
        visibility: visible !important;
    }
    [data-testid="stExpandSidebarButton"] {
        position: fixed !important;
        top: 50vh !important;
        left: 0 !important;
        transform: translateY(-50%) !important;
        z-index: 999999 !important;
    }
    [data-testid="stSidebarCollapseButton"] button svg,
    [data-testid="stExpandSidebarButton"] svg {
        color: #64748B !important;
        fill: #64748B !important;
    }
    [data-testid="stSidebarCollapseButton"] button:hover,
    [data-testid="stExpandSidebarButton"]:hover {
        background: #E0F2FE !important;
    }
    [data-testid="stSidebarCollapseButton"] button:hover svg,
    [data-testid="stExpandSidebarButton"]:hover svg {
        color: #0284C7 !important;
        fill: #0284C7 !important;
    }
    .main-title {
        background: transparent;
        color: #0F172A;
        font-size: 1.75rem;
        font-weight: 700;
        letter-spacing: -0.02em;
        padding: 0 7.5rem 0.75rem 0;
        margin-bottom: 1.25rem;
        border-bottom: 1px solid #E2E8F0;
    }
    .price-badge {
        font-size: 2.2rem;
        font-weight: 800;
        color: #0284C7;
        line-height: 1.2;
        margin: 0.25rem 0 0.75rem 0;
    }
    .st-key-card_vitrine,
    .st-key-card_efetivo,
    .st-key-card_perfil {
        background: #FFFFFF !important;
        border: none !important;
        border-radius: 16px !important;
        padding: 1.35rem 1.5rem !important;
        box-shadow: 0 8px 24px rgba(15, 23, 42, 0.08), 0 2px 6px rgba(15, 23, 42, 0.04) !important;
    }
    [data-testid="stMainBlockContainer"] [data-testid="stExpander"] details {
        background: #FFFFFF !important;
        border: none !important;
        border-radius: 16px !important;
        padding: 0.25rem 0.45rem !important;
        box-shadow: 0 8px 24px rgba(15, 23, 42, 0.08), 0 2px 6px rgba(15, 23, 42, 0.04) !important;
    }
    div[data-testid="stMetric"] {
        background: #F8FAFC;
        border: none !important;
        border-radius: 14px;
        padding: 1rem 1.2rem;
        height: 148px !important;
        min-height: 148px !important;
        display: flex;
        flex-direction: column;
        justify-content: flex-start;
        box-sizing: border-box;
        box-shadow: 0 4px 14px rgba(15, 23, 42, 0.06), 0 1px 3px rgba(15, 23, 42, 0.04);
    }
    .range-text {
        font-size: 1.05rem;
        font-weight: 500;
        color: #475569;
    }
    .cluster-tag {
        display: inline-block;
        background-color: #E0F2FE;
        color: #0369A1;
        font-weight: 600;
        padding: 0.35rem 0.8rem;
        border-radius: 9999px;
        font-size: 0.95rem;
        margin-bottom: 0.5rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def carregar_modelos():
    """Carrega o preditor de preços LightGBM e o clusterizador K-Means."""
    predictor = PropertyPricePredictor(model_path=BEST_MODEL_PATH)
    clusterer = PropertyClusterer.load_trained(model_path=KMEANS_MODEL_PATH)
    return predictor, clusterer


@st.cache_data
def carregar_dados_analiticos():
    """Carrega a base de dados para obtenção de listas de bairros, subtipos reais e estatísticas dos clusters."""
    if CANONICAL_CLUSTERED_PATH.exists():
        df = pd.read_parquet(CANONICAL_CLUSTERED_PATH)
    elif CANONICAL_PARQUET_PATH.exists():
        df = pd.read_parquet(CANONICAL_PARQUET_PATH)
    else:
        df = pd.DataFrame()

    bairros = []
    if not df.empty and "bairro" in df.columns:
        bairros = sorted(df["bairro"].dropna().unique().tolist())

    subtipos_por_tipo = {
        "Apartamentos": ["Padrão", "Kitnet", "Cobertura", "Duplex", "Cobertura Duplex", "Alto Padrão", "Studio", "Térreo", "Flat"],
        "Casas": ["Padrão", "Condomínio", "Sobrado", "Comercial", "Área De Lazer", "Sobrado Condomínio", "Chácara", "Edícula", "Alto Padrão", "Kitnet", "Geminada", "Fundos", "Chalé"],
    }
    if not df.empty and {"tipo", "subtipo"}.issubset(df.columns):
        mapa_real = {}
        for tipo_imovel, grupo in df.groupby("tipo"):
            contagem = grupo["subtipo"].dropna().value_counts()
            opcoes = [str(s).strip() for s in contagem.index.tolist() if str(s).strip()]
            if "Padrão" in opcoes:
                opcoes.remove("Padrão")
                opcoes.insert(0, "Padrão")
            if opcoes:
                mapa_real[str(tipo_imovel)] = opcoes
        if mapa_real:
            subtipos_por_tipo.update(mapa_real)

    return df, bairros, subtipos_por_tipo


def renderizar_submercados(clusterer: PropertyClusterer, df_dados: pd.DataFrame) -> None:
    """Renderiza os gráficos analíticos de zoneamento e submercados de Araraquara."""
    st.subheader("Zoneamento do Mercado Imobiliário via Algoritmo K-Means")
    st.write(
        "A clusterização combina as coordenadas geográficas (latitude, longitude) e o valor do metro quadrado "
        "(preço/m²) para segmentar o município em submercados urbanos coerentes:"
    )

    clusters_info = []
    for c_id, prof in clusterer.cluster_profiles.items():
        clusters_info.append({
            "ID": c_id,
            "Submercado": f"{prof['titulo_curto']} (Cluster {c_id})",
            "Preço Médio / m²": prof["preco_m2_medio"],
            "Preço Médio Formatado": f"R$ {prof['preco_m2_medio']:,.2f} / m²",
            "Preço Mediano / m²": f"R$ {prof['preco_m2_mediana']:,.2f}",
            "Total de Imóveis": prof["total_imoveis"],
            "Bairros Representativos": ", ".join(prof["principais_bairros"][:3]),
        })

    df_clusters = pd.DataFrame(clusters_info).sort_values(by="Preço Médio / m²", ascending=True)

    fig_clusters = px.bar(
        df_clusters,
        x="Preço Médio / m²",
        y="Submercado",
        orientation="h",
        text_auto=True,
        color="Preço Médio / m²",
        color_continuous_scale="Teal",
        range_color=[
            df_clusters["Preço Médio / m²"].min() * 0.4,
            df_clusters["Preço Médio / m²"].max(),
        ],
        hover_data={
            "Submercado": False,
            "Preço Médio / m²": False,
            "Preço Médio Formatado": True,
            "Preço Mediano / m²": True,
            "Total de Imóveis": True,
            "Bairros Representativos": True,
        },
        labels={
            "Preço Médio / m²": "Preço Médio por m² (R$)",
            "Submercado": "Submercado Urbano",
            "Preço Médio Formatado": "Preço Médio / m²",
        },
    )
    fig_clusters.update_traces(
        texttemplate="R$ %{x:,.2f} / m²",
        textposition="inside",
        insidetextanchor="end",
        textfont=dict(color="#FFFFFF", weight="bold"),
    )
    fig_clusters.update_xaxes(visible=False, showticklabels=False, showgrid=False, zeroline=False)
    fig_clusters.update_layout(
        coloraxis_showscale=False,
        yaxis_title="",
        margin=dict(l=10, r=20, t=20, b=10),
        height=320,
    )
    st.plotly_chart(fig_clusters, use_container_width=True)

    if not df_dados.empty and "area_m2" in df_dados.columns and "cluster_nome" in df_dados.columns:
        st.divider()
        st.subheader("Dispersão: Área Útil vs. Preço por m² por Submercado")

        df_scatter = df_dados[
            (df_dados["area_m2"] >= 15)
            & (df_dados["area_m2"] <= 800)
            & (df_dados["preco_por_m2"] <= 18000)
        ].copy()

        fig_scatter = px.scatter(
            df_scatter,
            x="area_m2",
            y="preco_por_m2",
            color="cluster_nome",
            range_x=[15, 800],
            opacity=0.72,
            hover_name="bairro",
            hover_data={
                "tipo": True,
                "area_m2": ":.1f",
                "preco_por_m2": ":,.2f",
                "preco_mediana": ":,.2f",
                "cluster_nome": False,
            },
            labels={
                "area_m2": "Área Útil (m²)",
                "preco_por_m2": "Preço / m² (R$)",
                "preco_mediana": "Preço Total (R$)",
                "cluster_nome": "Submercado (K-Means)",
                "tipo": "Tipo",
            },
            color_discrete_sequence=["#0284C7", "#0F172A", "#0D9488", "#64748B"],
        )
        fig_scatter.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            xaxis=dict(showgrid=True, gridcolor="#F1F5F9"),
            yaxis=dict(showgrid=True, gridcolor="#F1F5F9"),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
            margin=dict(l=10, r=10, t=40, b=10),
            height=420,
        )
        st.plotly_chart(fig_scatter, use_container_width=True)

        st.divider()
        st.subheader("Distribuição do Preço por m² nos 10 Bairros com Maior Oferta")

        top_10_bairros = df_dados["bairro"].value_counts().head(10).index.tolist()
        df_box = df_dados[
            (df_dados["bairro"].isin(top_10_bairros))
            & (df_dados["preco_por_m2"] <= 18000)
        ].copy()

        ordem_bairros = (
            df_box.groupby("bairro")["preco_por_m2"]
            .median()
            .sort_values(ascending=False)
            .index.tolist()
        )

        fig_box = px.box(
            df_box,
            x="preco_por_m2",
            y="bairro",
            orientation="h",
            category_orders={"bairro": ordem_bairros},
            color_discrete_sequence=["#0284C7"],
            labels={
                "preco_por_m2": "Preço por m² (R$)",
                "bairro": "Bairro",
            },
        )
        fig_box.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            xaxis=dict(title="Preço por m² (R$)", showgrid=True, gridcolor="#F1F5F9"),
            yaxis=dict(title="", showgrid=False),
            margin=dict(l=10, r=20, t=20, b=10),
            height=440,
        )
        st.plotly_chart(fig_box, use_container_width=True)


def renderizar_metricas_modelo(predictor: PropertyPricePredictor) -> None:
    """Renderiza as métricas estatísticas e a importância das variáveis do modelo LightGBM."""
    st.subheader("Performance Estatística do Algoritmo Campeão")
    col_t1, col_t2, col_t3, col_t4 = st.columns(4)
    with col_t1:
        st.metric("R² (Coef. Determinação)", "0.7623", help="76,2% da variância de mercado explicada pelo modelo.")
    with col_t2:
        st.metric("MAPE (Erro % Médio)", "24.19%", help="Erro percentual médio no conjunto de teste independente.")
    with col_t3:
        st.metric("MedAE (Erro Mediano)", "R$ 79.744,92", help="Em 50% dos imóveis, o desvio foi menor que R$ 80 mil.")
    with col_t4:
        st.metric("Acerto Comercial (±20%)", "55.16%", help="Percentual de imóveis preditos com desvio comercial até 20%.")

    st.info(
        "O modelo final foi construído utilizando **LightGBM Regressor** com alvo log-transformado "
        "e pré-processador Scikit-Learn (imputação robusta de nulos, One-Hot Encoding e RobustScaler). "
        "A validação foi conduzida via 5-Fold Cross Validation sobre a base canônica desduplicada."
    )

    st.divider()
    st.subheader("Top 10 Variáveis de Maior Importância no Modelo (LightGBM)")

    preprocessor_step = predictor.pipeline.named_steps.get("preprocessor")
    regressor_step = predictor.pipeline.named_steps.get("regressor")
    lgbm_model = getattr(regressor_step, "regressor_", regressor_step)

    if preprocessor_step is not None and hasattr(lgbm_model, "feature_importances_"):
        raw_feature_names = preprocessor_step.get_feature_names_out()
        importances = lgbm_model.feature_importances_

        nomes_amigaveis = {
            "area_m2": "Área Útil (m²)",
            "area_terreno_m2": "Área do Terreno (m²)",
            "dist_centro_km": "Distância ao Centro (km)",
            "area_por_quarto": "Área por Quarto (m²)",
            "valor_condominio": "Valor do Condomínio (R$)",
            "valor_iptu": "Valor do IPTU (R$)",
            "encargo_total": "Encargo Mensal Total (R$)",
            "encargo_por_m2": "Encargo por m² (R$/m²)",
            "quartos": "Quartos",
            "banheiros": "Banheiros",
            "garagens": "Vagas de Garagem",
            "banheiros_por_quarto": "Banheiros por Quarto",
            "garagens_por_quarto": "Vagas por Quarto",
            "tem_garagem": "Possui Garagem",
            "tem_condominio": "Possui Condomínio",
            "tem_iptu": "Possui IPTU",
            "tem_geoloc": "Possui Geolocalização",
        }

        def formatar_nome_feature(nome_bruto: str) -> str:
            limpo = (
                nome_bruto.replace("num__", "")
                .replace("cat__", "")
                .replace("bin__", "")
            )
            if limpo in nomes_amigaveis:
                return nomes_amigaveis[limpo]
            if limpo.startswith("bairro_"):
                return f"Bairro: {limpo.replace('bairro_', '')}"
            if limpo.startswith("tipo_"):
                return f"Tipo: {limpo.replace('tipo_', '')}"
            if limpo.startswith("subtipo_"):
                return f"Subtipo: {limpo.replace('subtipo_', '')}"
            return limpo

        total_imp = float(np.sum(importances)) if np.sum(importances) > 0 else 1.0
        df_imp = pd.DataFrame(
            {
                "Variável": [formatar_nome_feature(f) for f in raw_feature_names],
                "Importância (Splits)": importances,
                "Peso Relativo (%)": (importances / total_imp) * 100.0,
            }
        )
        df_top10_imp = (
            df_imp.sort_values(by="Importância (Splits)", ascending=False)
            .head(10)
            .sort_values(by="Importância (Splits)", ascending=True)
        )

        fig_imp = px.bar(
            df_top10_imp,
            x="Peso Relativo (%)",
            y="Variável",
            orientation="h",
            text_auto=True,
            color="Peso Relativo (%)",
            color_continuous_scale="Teal",
            range_color=[
                df_top10_imp["Peso Relativo (%)"].min() * 0.4,
                df_top10_imp["Peso Relativo (%)"].max(),
            ],
            hover_data={
                "Variável": False,
                "Peso Relativo (%)": ":.2f",
                "Importância (Splits)": True,
            },
            labels={
                "Peso Relativo (%)": "Peso Relativo (%)",
                "Variável": "Variável Preditiva",
            },
        )
        fig_imp.update_traces(
            texttemplate="%{x:.1f}%",
            textposition="inside",
            insidetextanchor="end",
            textfont=dict(color="#FFFFFF", weight="bold"),
        )
        fig_imp.update_xaxes(visible=False, showticklabels=False, showgrid=False, zeroline=False)
        fig_imp.update_layout(
            coloraxis_showscale=False,
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            yaxis_title="",
            margin=dict(l=10, r=20, t=20, b=10),
            height=380,
        )
        st.plotly_chart(fig_imp, use_container_width=True)


# Inicialização dos dados e modelos
try:
    predictor, clusterer = carregar_modelos()
    df_dados, lista_bairros, subtipos_por_tipo = carregar_dados_analiticos()
except Exception as e:
    st.error(f"Erro ao inicializar os modelos: {e}. Certifique-se de executar o pipeline primeiro.")
    st.stop()


# Faixa Superior do Site
st.markdown("<div class='main-title'>Avaliação Preditiva e Submercados Imobiliários</div>", unsafe_allow_html=True)

# Layout: Barra Lateral com Formulário Reativo e Área Central com Resultados
with st.sidebar:
    with st.container(border=True, key="sidebar_card"):
        st.markdown("<div class='sidebar-card-title'>Características do Imóvel</div>", unsafe_allow_html=True)
        col_tipo1, col_tipo2 = st.columns(2)
        with col_tipo1:
            tipo = st.selectbox("Tipo de Imóvel", ["Apartamentos", "Casas"], index=0, key="tipo_imovel")

        if st.session_state.get("tipo_anterior") != tipo:
            st.session_state["tipo_anterior"] = tipo
            st.session_state["valor_condominio_input"] = 350.0 if tipo == "Apartamentos" else 0.0

        opcoes_subtipo = subtipos_por_tipo.get(tipo, ["Padrão"])
        with col_tipo2:
            subtipo = st.selectbox(
                "Subtipo",
                options=opcoes_subtipo,
                index=0,
                key=f"subtipo_{tipo}",
            )

        # Seleção do Bairro
        bairro_padrao_idx = (
            lista_bairros.index("Centro") if "Centro" in lista_bairros else 0
        )
        bairro = st.selectbox(
            "Bairro em Araraquara",
            options=lista_bairros if lista_bairros else ["Centro", "Vila Harmonia", "Vila Xavier", "Selmi Dei"],
            index=bairro_padrao_idx,
        )

        area_m2 = st.number_input(
            "Área Útil / Privativa (m²)",
            min_value=15.0,
            max_value=2500.0,
            value=72.0,
            step=1.0,
            help="Área útil construída do imóvel em metros quadrados.",
        )

        col_c1, col_c2, col_c3 = st.columns(3)
        with col_c1:
            quartos = st.number_input("Quartos", min_value=1, max_value=12, value=2, step=1)
        with col_c2:
            banheiros = st.number_input("Banheiros", min_value=1, max_value=10, value=2, step=1)
        with col_c3:
            garagens = st.number_input("Vagas", min_value=0, max_value=10, value=1, step=1)

        with st.expander("Encargos Financeiros", expanded=False):
            col_enc1, col_enc2 = st.columns(2)
            with col_enc1:
                valor_condominio = st.number_input(
                    "Condomínio (R$/mês)",
                    min_value=0.0,
                    max_value=20000.0,
                    step=25.0,
                    key="valor_condominio_input",
                )
            with col_enc2:
                valor_iptu = st.number_input(
                    "IPTU (R$/mês)",
                    min_value=0.0,
                    max_value=10000.0,
                    value=45.0,
                    step=10.0,
                )

        submit_btn = st.button("Calcular Estimativa de Mercado", use_container_width=True, type="primary")

    st.markdown(
        "<div class='sidebar-legend'>Preencha as informações para calcular o valor de mercado e a zona regional.</div>",
        unsafe_allow_html=True,
    )

# Execução do Cálculo (na carga inicial ou ao acionar o botão)
if submit_btn or "calculo_atual" not in st.session_state:
    with st.spinner("Processando variáveis espaciais e executando inferência dos modelos..."):
        # 1. Inferência de Preço de Vitrine (Anúncio) via LightGBM
        resultado_preco = predictor.predict(
            tipo=tipo,
            area_m2=area_m2,
            bairro=bairro,
            quartos=quartos,
            banheiros=banheiros,
            garagens=garagens,
            subtipo=subtipo,
            valor_condominio=valor_condominio,
            valor_iptu=valor_iptu,
        )

        # 2. Classificação de Cluster e Perfil Regional via K-Means
        perfil_cluster = clusterer.predict_cluster(
            preco_por_m2=resultado_preco["preco_m2_estimado"],
            bairro=bairro,
        )

        st.session_state["calculo_atual"] = {
            "resultado_preco": resultado_preco,
            "perfil_cluster": perfil_cluster,
            "tipo": tipo,
            "subtipo": subtipo,
            "bairro": bairro,
            "area_m2": area_m2,
            "valor_condominio": valor_condominio,
        }

# Renderização persistente do último cálculo executado
if "calculo_atual" in st.session_state:
    calc = st.session_state["calculo_atual"]
    resultado_preco = calc["resultado_preco"]
    perfil_cluster = calc["perfil_cluster"]
    tipo = calc["tipo"]
    subtipo = calc["subtipo"]
    bairro = calc["bairro"]
    area_m2 = calc["area_m2"]
    valor_condominio = calc["valor_condominio"]

    preco_anuncio_estimado = resultado_preco["preco_estimado"]
    preco_anuncio_min = resultado_preco["faixa_min_mercado"]
    preco_anuncio_max = resultado_preco["faixa_max_mercado"]
    preco_m2_anuncio = resultado_preco["preco_m2_estimado"]

    # Cálculo do Preço Efetivo (Transação com Deságio de 8% a 15%)
    taxa_desagio_base = 0.08
    taxa_desagio_max = 0.15

    preco_efetivo_estimado = preco_anuncio_estimado * (1 - taxa_desagio_base)
    preco_efetivo_min = preco_anuncio_estimado * (1 - taxa_desagio_max)
    preco_efetivo_max = preco_anuncio_estimado * (1 - 0.05)  # Mínimo deságio de 5%

    # Exibição dos Resultados: Cards de Preço Lado a Lado
    col_preco1, col_preco2 = st.columns(2)

    with col_preco1:
        with st.container(border=True, key="card_vitrine"):
            st.subheader("Estimativa Preditiva de Anúncio (Preço de Vitrine)")
            st.markdown(
                f"<div class='price-badge' style='color:#64748B; font-size:2.1rem;'>R$ {preco_anuncio_estimado:,.2f}</div>",
                unsafe_allow_html=True,
            )
            st.info(
                f"**Faixa Comercial Anunciada (±10%):** R\\$ {preco_anuncio_min:,.2f} até R\\$ {preco_anuncio_max:,.2f}"
            )
            st.markdown(f"**Preço Médio por m² (Anúncio):** R\\$ {preco_m2_anuncio:,.2f} / m²")

    with col_preco2:
        with st.container(border=True, key="card_efetivo"):
            st.subheader("Preço Efetivo Estimado (Transação Real)")
            st.markdown(
                f"<div class='price-badge' style='font-size:2.1rem;'>R$ {preco_efetivo_estimado:,.2f}</div>",
                unsafe_allow_html=True,
            )
            st.success(
                f"**Faixa de Negociação (Deságio de 5% a 15%):** R\\$ {preco_efetivo_min:,.2f} até R\\$ {preco_efetivo_max:,.2f}"
            )
            preco_m2_efetivo = preco_efetivo_estimado / area_m2 if area_m2 > 0 else 0.0
            st.markdown(f"**Preço Médio por m² (Efetivo):** R\\$ {preco_m2_efetivo:,.2f} / m²")

    # Alerta sobre Encargos (Condomínio Alto)
    custo_condominio_m2 = valor_condominio / area_m2 if area_m2 > 0 else 0
    if tipo == "Apartamentos" and custo_condominio_m2 > 12.0:
        st.warning(
            f"Atenção: O custo de condomínio (R\\$ {custo_condominio_m2:.2f}/m²) está muito acima da média local. "
            "Na prática comercial, encargos fixos elevados depreciam o ativo, exigindo uma margem de deságio mais severa na negociação final."
        )

    # Card de Perfil Regional
    with st.container(border=True, key="card_perfil"):
        st.subheader("Perfil Regional e Submercado Imobiliário")
        st.markdown(f"<span class='cluster-tag'>{perfil_cluster['nome_cluster']}</span>", unsafe_allow_html=True)
        st.write(f"**Diagnóstico Urbano:** {perfil_cluster['descricao']}")

        col_m1, col_m2, col_m3 = st.columns(3)
        with col_m1:
            st.metric(
                "Preço Médio do Submercado",
                f"R$ {perfil_cluster['preco_m2_medio']:,.2f} / m²",
                delta=f"{((preco_m2_anuncio - perfil_cluster['preco_m2_medio']) / perfil_cluster['preco_m2_medio'] * 100.0):+.1f}% vs região",
            )
        with col_m2:
            st.metric("Imóveis no Cluster", f"{perfil_cluster['total_imoveis']} un.")
        with col_m3:
            st.metric("Bairro Informado", f"{bairro}")

        st.caption(f"**Bairros característicos deste submercado:** {', '.join(perfil_cluster['principais_bairros'])}")

    # Mapa Minimizado por Padrão
    with st.expander("Localização Estimada no Município (Expandir Mapa)", expanded=False):
        lat_imovel = perfil_cluster.get("latitude_utilizada", CENTRO_ARARAQUARA_LAT)
        lon_imovel = perfil_cluster.get("longitude_utilizada", CENTRO_ARARAQUARA_LON)

        mapa_imovel = folium.Map(
            location=[lat_imovel, lon_imovel],
            zoom_start=13,
            tiles="OpenStreetMap",
            control_scale=True,
        )

        tooltip_texto = (
            f"<b>Bairro:</b> {bairro}<br>"
            f"<b>Imóvel:</b> {tipo} ({subtipo})<br>"
            f"<b>Preço Estimado:</b> R$ {preco_anuncio_estimado:,.2f}"
        )

        folium.Marker(
            location=[lat_imovel, lon_imovel],
            tooltip=folium.Tooltip(tooltip_texto, sticky=True),
            popup=folium.Popup(tooltip_texto, max_width=260),
        ).add_to(mapa_imovel)

        st_folium(
            mapa_imovel,
            use_container_width=True,
            height=420,
            returned_objects=[],
        )
        st.caption(f"Coordenadas de referência: Lat {lat_imovel:.4f}, Lon {lon_imovel:.4f}")

    # Campo de Análise Técnica (Recolhido por Padrão)
    with st.expander("Campo de Análise Técnica", expanded=False):
        tab_submercados, tab_metricas = st.tabs(
            ["Submercados de Araraquara", "Métricas do Modelo (LightGBM)"]
        )
        with tab_submercados:
            renderizar_submercados(clusterer, df_dados)
        with tab_metricas:
            renderizar_metricas_modelo(predictor)
