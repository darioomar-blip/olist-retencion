"""
Olist — Dashboard de retención.
Streamlit app que convierte los notebooks del proyecto en una vista interactiva.

Correr local:   streamlit run app.py
Deploy:         conectar el repo en https://share.streamlit.io
"""
from pathlib import Path
import pandas as pd
import numpy as np
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

# ---------------------------------------------------------------- CONFIG
ROOT = Path(__file__).parent
DATA = ROOT / "data" / "processed"
TABLES = ROOT / "outputs" / "tables"

st.set_page_config(
    page_title="Olist — Análisis de retención",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="collapsed",
)

# Paleta del proyecto
AZUL = "#2b6cb0"
NARANJA = "#dd6b20"
GRIS = "#a0aec0"
NEGRO = "#1a202c"


# ---------------------------------------------------------------- LOADERS
@st.cache_data(show_spinner=False)
def load_data():
    om = pd.read_parquet(DATA / "order_master.parquet")
    cm = pd.read_parquet(DATA / "customer_master.parquet")
    rfm = pd.read_parquet(DATA / "rfm_segmentos.parquet")
    forecast = pd.read_csv(TABLES / "forecast_28_dias.csv", parse_dates=["fecha"])
    fcst_metricas = pd.read_csv(TABLES / "forecast_metricas.csv")
    modelo_metricas = pd.read_csv(TABLES / "modelo_metricas.csv")
    return om, cm, rfm, forecast, fcst_metricas, modelo_metricas


@st.cache_data(show_spinner=False)
def matriz_cohorte_pct(om):
    df = om[["customer_unique_id", "order_purchase_timestamp"]].copy()
    df["mes"] = df["order_purchase_timestamp"].dt.to_period("M")
    primer = df.groupby("customer_unique_id")["mes"].min().rename("mes_cohorte")
    df = df.merge(primer, on="customer_unique_id", how="left")
    df["offset"] = (df["mes"] - df["mes_cohorte"]).apply(lambda p: p.n)
    n = (df.groupby(["mes_cohorte", "offset"])["customer_unique_id"]
           .nunique().unstack(fill_value=0).sort_index())
    pct = n.div(n.iloc[:, 0], axis=0) * 100
    pct = pct[n.iloc[:, 0] >= 100].iloc[:, :16]
    pct.index = pct.index.astype(str)
    return pct


# ---------------------------------------------------------------- LOAD
try:
    om, cm, rfm, forecast, fcst_metricas, modelo_metricas = load_data()
except FileNotFoundError as e:
    st.error(
        f"No encuentro los parquets de `data/processed/`. "
        f"Corre los 4 notebooks primero (`notebooks/01..04`) para generarlos.\n\n{e}"
    )
    st.stop()


# ---------------------------------------------------------------- HEADER
st.title("Olist no tiene clientes: tiene compradores de una vez")
st.markdown(
    "Análisis interactivo del marketplace brasileño Olist (2016-2018). "
    "Los notebooks del proyecto están en "
    "[github.com/darioomar-blip/olist-retencion]"
    "(https://github.com/darioomar-blip/olist-retencion)."
)
st.markdown("---")


# ---------------------------------------------------------------- TABS
tab1, tab2, tab3 = st.tabs([
    "1. Cohortes y retención",
    "2. Segmentos y simulador",
    "3. Forecast",
])


# ============================================================== TAB 1
with tab1:
    st.subheader("Lo que el dato dice antes de cualquier modelo")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Pedidos delivered", f"{len(om):,}")
    c2.metric("Clientes únicos", f"{cm['customer_unique_id'].nunique():,}")
    c3.metric("Tasa de recompra", f"{cm['recompra'].mean()*100:.2f}%")
    c4.metric("Revenue total", f"R$ {om['precio_total'].sum()/1e6:.1f}M")

    st.markdown(
        "El 97% de los clientes hacen exactamente una compra. "
        "El heatmap de abajo demuestra que el problema **no** es de timing ni de cohorte específica — "
        "es estructural."
    )

    pct = matriz_cohorte_pct(om)
    fig = px.imshow(
        pct.iloc[:, 1:].values,
        labels=dict(x="Meses desde primer pedido", y="Cohorte", color="% retención"),
        x=pct.columns[1:],
        y=pct.index,
        color_continuous_scale="YlOrRd",
        aspect="auto",
        zmin=0, zmax=3,
        text_auto=".1f",
    )
    fig.update_layout(
        title=dict(text="Retención mensual por cohorte de adquisición",
                   font=dict(size=15)),
        height=550,
        coloraxis_colorbar=dict(title="% ret."),
    )
    fig.update_traces(textfont_size=9)
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")
    st.subheader("Evolución mensual de la adquisición")
    mensual = (om.assign(mes=lambda d: d["order_purchase_timestamp"].dt.to_period("M").dt.to_timestamp())
                 .groupby("mes").size().rename("pedidos").reset_index())
    fig2 = px.area(mensual, x="mes", y="pedidos",
                   color_discrete_sequence=[AZUL])
    fig2.add_vline(x="2017-11-24", line_dash="dash", line_color=NARANJA,
                   annotation_text="Black Friday 2017",
                   annotation_position="top")
    fig2.update_layout(height=350, yaxis_title="Pedidos",
                       xaxis_title=None, showlegend=False)
    st.plotly_chart(fig2, use_container_width=True)


# ============================================================== TAB 2
with tab2:
    st.subheader("Cuatro segmentos, uno solo defendible para reactivar")

    resumen = (rfm.groupby("segmento")
                  .agg(clientes=("customer_unique_id", "count"),
                       recencia_mediana=("recencia", "median"),
                       frecuencia_mediana=("frecuencia", "median"),
                       monetario_total=("monetario", "sum"))
                  .reset_index()
                  .sort_values("monetario_total", ascending=False))
    resumen["pct_clientes"] = resumen["clientes"] / resumen["clientes"].sum() * 100
    resumen["pct_revenue"] = resumen["monetario_total"] / resumen["monetario_total"].sum() * 100

    col_a, col_b = st.columns([1.2, 1])
    with col_a:
        st.markdown("**Resumen por segmento**")
        st.dataframe(
            resumen.assign(
                monetario_total=lambda d: d["monetario_total"].map(lambda x: f"R$ {x/1000:.0f}k"),
                pct_clientes=lambda d: d["pct_clientes"].map(lambda x: f"{x:.1f}%"),
                pct_revenue=lambda d: d["pct_revenue"].map(lambda x: f"{x:.1f}%"),
            ),
            use_container_width=True,
            hide_index=True,
        )
    with col_b:
        fig3 = px.bar(resumen.sort_values("monetario_total"),
                      y="segmento", x="monetario_total",
                      orientation="h",
                      color="segmento",
                      color_discrete_map={
                          "recompradores": AZUL,
                          "recientes_alto_valor": NARANJA,
                          "recientes_bajo_valor": "#38a169",
                          "dormidos": GRIS,
                      },
                      title="Revenue por segmento (R$)")
        fig3.update_layout(showlegend=False, height=320, yaxis_title=None, xaxis_title="R$")
        st.plotly_chart(fig3, use_container_width=True)

    st.markdown("---")
    st.subheader("Simulador de reactivación")
    st.caption(
        "Cuánto revenue incremental sale si llevas un % del segmento elegido "
        "a una frecuencia objetivo. **Es un techo teórico, no una proyección** — "
        "el modelo del notebook 03 tiene AUC 0.58 en test, la señal individual es débil."
    )

    seg_options = list(resumen["segmento"].values)
    default_idx = seg_options.index("recientes_alto_valor") if "recientes_alto_valor" in seg_options else 0
    col_s1, col_s2, col_s3 = st.columns(3)
    seg_sel = col_s1.selectbox("Segmento a reactivar", seg_options, index=default_idx)
    pct_reactivar = col_s2.slider("% del segmento que reactivas", 0, 100, 20, step=5)
    freq_objetivo = col_s3.slider("Frecuencia objetivo (pedidos por cliente)", 1.0, 4.0, 2.0, 0.1)

    seg_df = rfm[rfm["segmento"] == seg_sel]
    n_target = int(len(seg_df) * pct_reactivar / 100)
    pedidos_actuales = seg_df["frecuencia"].sum() * (pct_reactivar / 100)
    pedidos_objetivo = n_target * freq_objetivo
    pedidos_incr = max(0, pedidos_objetivo - pedidos_actuales)

    recompradores = rfm[rfm["segmento"] == "recompradores"]
    ticket_medio = (recompradores["monetario"] / recompradores["frecuencia"]).mean() if len(recompradores) else om["precio_total"].mean()
    revenue_incr = pedidos_incr * ticket_medio
    revenue_total = om["precio_total"].sum()

    col_m1, col_m2, col_m3, col_m4 = st.columns(4)
    col_m1.metric("Clientes a reactivar", f"{n_target:,}")
    col_m2.metric("Pedidos incrementales", f"{pedidos_incr:,.0f}")
    col_m3.metric("Revenue incremental", f"R$ {revenue_incr/1e6:.2f}M")
    col_m4.metric("Lift sobre revenue total", f"+{revenue_incr/revenue_total*100:.1f}%")

    st.markdown(
        f"**Lectura:** con esos supuestos, contactar al {pct_reactivar}% de **{seg_sel}** "
        f"para llevarlos a {freq_objetivo:.1f} pedidos generaría R$ {revenue_incr/1e6:.2f}M. "
        "El modelo logístico advierte que la realidad será una fracción de este número — "
        "úsalo para dimensionar budget, no para prometer revenue."
    )


# ============================================================== TAB 3
with tab3:
    st.subheader("Forecast de demanda diaria (Prophet ganó a SARIMA)")

    st.markdown(
        "Prophet redujo el RMSE en test 32% vs SARIMA porque modela los festivos "
        "comerciales brasileños como eventos discretos. El forecast precalculado va a 28 días; "
        "usa el slider para acortar el horizonte mostrado."
    )

    horizonte = st.slider("Horizonte a mostrar (días)", 7, 28, 28, step=7)
    fcst_view = forecast.head(horizonte).copy()

    col_t1, col_t2, col_t3 = st.columns(3)
    col_t1.metric("Pedidos esperados", f"{fcst_view['pedidos_estimados'].sum():,.0f}")
    col_t2.metric("Banda inferior (IC 80%)", f"{fcst_view['lim_inf'].sum():,.0f}")
    col_t3.metric("Banda superior (IC 80%)", f"{fcst_view['lim_sup'].sum():,.0f}")

    # Histórico últimos 60 días + forecast
    serie = (om.assign(fecha=lambda d: d["order_purchase_timestamp"].dt.floor("D"))
               .groupby("fecha").size().rename("pedidos").reset_index())
    serie = serie[serie["fecha"] <= "2018-08-31"]
    serie_recortada = serie[serie["fecha"] >= serie["fecha"].max() - pd.Timedelta(days=60)]

    fig4 = go.Figure()
    fig4.add_trace(go.Scatter(
        x=serie_recortada["fecha"], y=serie_recortada["pedidos"],
        mode="lines", name="Observado",
        line=dict(color=NEGRO, width=1.5),
    ))
    fig4.add_trace(go.Scatter(
        x=fcst_view["fecha"], y=fcst_view["lim_sup"],
        mode="lines", line=dict(width=0), showlegend=False,
    ))
    fig4.add_trace(go.Scatter(
        x=fcst_view["fecha"], y=fcst_view["lim_inf"],
        mode="lines", fill="tonexty", fillcolor="rgba(43,108,176,0.2)",
        line=dict(width=0), name="Banda IC 80%",
    ))
    fig4.add_trace(go.Scatter(
        x=fcst_view["fecha"], y=fcst_view["pedidos_estimados"],
        mode="lines", name="Forecast Prophet",
        line=dict(color=AZUL, width=2.5),
    ))
    fig4.update_layout(
        height=450, yaxis_title="Pedidos", xaxis_title=None,
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
    )
    st.plotly_chart(fig4, use_container_width=True)

    st.markdown("---")
    st.subheader("Comparación Prophet vs SARIMA en el test set")
    st.dataframe(
        fcst_metricas.assign(
            **{
                "MAPE_%": lambda d: d["MAPE_%"].round(1),
                "MAE": lambda d: d["MAE"].round(1),
                "RMSE": lambda d: d["RMSE"].round(1),
            }
        ),
        use_container_width=True,
        hide_index=True,
    )


# ---------------------------------------------------------------- FOOTER
st.markdown("---")
st.caption(
    "Dario Omar — proyecto de portafolio de data analyst. "
    "Notebooks, módulos y datos en el repositorio. "
    "Hecho con Python, scikit-learn, statsmodels, Prophet y Streamlit."
)
