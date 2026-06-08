"""
Cálculo de RFM (Recencia, Frecuencia, Valor monetario) y segmentación con K-Means.
"""
from __future__ import annotations
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score


def calcular_rfm(
    orders: pd.DataFrame,
    customer_col: str = "customer_unique_id",
    fecha_col: str = "order_purchase_timestamp",
    monto_col: str = "precio_total",
    fecha_corte: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """
    Calcula RFM por cliente.
    - Recencia: días entre la última compra y la fecha de corte.
    - Frecuencia: número de pedidos únicos.
    - Monetario: suma del monto.
    """
    if fecha_corte is None:
        fecha_corte = orders[fecha_col].max() + pd.Timedelta(days=1)

    rfm = (orders.groupby(customer_col)
                 .agg(ultima_compra=(fecha_col, "max"),
                      frecuencia=("order_id", "nunique"),
                      monetario=(monto_col, "sum"))
                 .reset_index())
    rfm["recencia"] = (fecha_corte - rfm["ultima_compra"]).dt.days
    rfm = rfm[[customer_col, "recencia", "frecuencia", "monetario"]]
    return rfm


def evaluar_k(rfm: pd.DataFrame, k_range=range(2, 9), random_state: int = 42) -> pd.DataFrame:
    """
    Para cada k en el rango, calcula inercia (elbow) y silhouette.
    Aplica log1p al monetario para reducir cola y estandariza.
    """
    X = rfm[["recencia", "frecuencia", "monetario"]].copy()
    X["monetario"] = np.log1p(X["monetario"])
    X["frecuencia"] = np.log1p(X["frecuencia"])
    X_std = StandardScaler().fit_transform(X)

    resultados = []
    # Para silhouette en datasets grandes, samplear 10k es razonable y rápido
    rng = np.random.default_rng(random_state)
    sample_idx = rng.choice(len(X_std), size=min(10_000, len(X_std)), replace=False)
    X_sample = X_std[sample_idx]

    for k in k_range:
        km = KMeans(n_clusters=k, random_state=random_state, n_init=10)
        labels = km.fit_predict(X_std)
        sil = silhouette_score(X_sample, km.predict(X_sample))
        resultados.append({"k": k, "inercia": km.inertia_, "silhouette": sil})

    return pd.DataFrame(resultados)


def ajustar_kmeans(rfm: pd.DataFrame, k: int, random_state: int = 42) -> tuple[pd.DataFrame, KMeans, StandardScaler]:
    """Ajusta K-Means con k clusters y devuelve rfm con columna 'cluster'."""
    X = rfm[["recencia", "frecuencia", "monetario"]].copy()
    X["monetario"] = np.log1p(X["monetario"])
    X["frecuencia"] = np.log1p(X["frecuencia"])
    scaler = StandardScaler().fit(X)
    X_std = scaler.transform(X)

    km = KMeans(n_clusters=k, random_state=random_state, n_init=10)
    labels = km.fit_predict(X_std)
    out = rfm.copy()
    out["cluster"] = labels
    return out, km, scaler


def caracterizar_segmentos(rfm: pd.DataFrame) -> pd.DataFrame:
    """Resumen de cada cluster: tamaño, R/F/M medianos, % del revenue total."""
    revenue_total = rfm["monetario"].sum()
    resumen = (rfm.groupby("cluster")
                  .agg(clientes=("cluster", "size"),
                       recencia_mediana=("recencia", "median"),
                       frecuencia_mediana=("frecuencia", "median"),
                       monetario_mediano=("monetario", "median"),
                       revenue_total=("monetario", "sum"))
                  .reset_index())
    resumen["pct_clientes"] = (resumen["clientes"] / resumen["clientes"].sum() * 100).round(1)
    resumen["pct_revenue"] = (resumen["revenue_total"] / revenue_total * 100).round(1)
    return resumen.sort_values("revenue_total", ascending=False).reset_index(drop=True)
