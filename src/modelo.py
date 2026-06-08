"""
Features de primer pedido, split temporal y métricas para el modelo de segundo pedido.
"""
from __future__ import annotations
import pandas as pd
import numpy as np
from sklearn.metrics import brier_score_loss, roc_auc_score


VENTANA_SEGUNDO_PEDIDO_DIAS = 180


def construir_first_order_features(
    om: pd.DataFrame,
    ventana_dias: int = VENTANA_SEGUNDO_PEDIDO_DIAS,
) -> pd.DataFrame:
    """
    Devuelve una fila por cliente con:
      - features de su PRIMER pedido (categoría, ticket, días entrega, rating, etc.)
      - target binario: tiene_segundo_pedido dentro de la ventana

    Solo incluye clientes cuyo primer pedido permite observar la ventana completa
    (primer pedido + ventana <= última fecha del dataset).
    """
    df = om[[
        "customer_unique_id", "order_id", "order_purchase_timestamp",
        "precio_total", "flete_total", "n_items", "cat_dominante",
        "dias_entrega", "dias_vs_promesa", "review_score",
        "tipo_pago_principal", "cuotas_max", "customer_state",
    ]].copy()
    df = df.dropna(subset=["customer_unique_id", "order_purchase_timestamp"])

    df = df.sort_values(["customer_unique_id", "order_purchase_timestamp"])
    df["rank"] = df.groupby("customer_unique_id").cumcount() + 1

    primeros = df[df["rank"] == 1].copy()
    primeros = primeros.rename(columns={"order_purchase_timestamp": "fecha_primer_pedido"})

    # Target: ¿hay un segundo pedido dentro de la ventana?
    siguientes = (df[df["rank"] >= 2]
                  .groupby("customer_unique_id")["order_purchase_timestamp"]
                  .min().rename("fecha_segundo_pedido"))
    primeros = primeros.merge(siguientes, on="customer_unique_id", how="left")
    primeros["dias_a_segundo"] = (
        primeros["fecha_segundo_pedido"] - primeros["fecha_primer_pedido"]
    ).dt.days
    primeros["tiene_segundo_pedido"] = (
        primeros["dias_a_segundo"].notna()
        & (primeros["dias_a_segundo"] <= ventana_dias)
    ).astype(int)

    # Solo conservar clientes con ventana de observación completa
    fecha_corte = om["order_purchase_timestamp"].max()
    primeros["fecha_corte_observacion"] = primeros["fecha_primer_pedido"] + pd.Timedelta(days=ventana_dias)
    primeros = primeros[primeros["fecha_corte_observacion"] <= fecha_corte].copy()

    # Features derivadas del primer pedido
    primeros["dia_semana"] = primeros["fecha_primer_pedido"].dt.dayofweek
    primeros["mes_compra_num"] = primeros["fecha_primer_pedido"].dt.month
    primeros["hora_compra"] = primeros["fecha_primer_pedido"].dt.hour
    primeros["entrega_tardia"] = (primeros["dias_vs_promesa"] > 0).astype(int)
    primeros["log_precio"] = np.log1p(primeros["precio_total"].clip(lower=0))
    primeros["log_dias_entrega"] = np.log1p(primeros["dias_entrega"].clip(lower=0))
    primeros["pago_credito"] = (primeros["tipo_pago_principal"] == "credit_card").astype(int)
    primeros["pago_boleto"] = (primeros["tipo_pago_principal"] == "boleto").astype(int)
    primeros["pago_voucher"] = (primeros["tipo_pago_principal"] == "voucher").astype(int)

    return primeros


def split_temporal(
    df: pd.DataFrame,
    fecha_col: str = "fecha_primer_pedido",
    pct_train: float = 0.7,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Timestamp]:
    """
    Split estricto por tiempo. Todo el train es estrictamente anterior al test.
    """
    df = df.sort_values(fecha_col)
    n_train = int(len(df) * pct_train)
    fecha_split = df.iloc[n_train][fecha_col]
    train = df[df[fecha_col] < fecha_split].copy()
    test = df[df[fecha_col] >= fecha_split].copy()
    return train, test, fecha_split


def reliability_table(y_true: np.ndarray, y_proba: np.ndarray, n_bins: int = 10) -> pd.DataFrame:
    """
    Tabla de calibración: bins de probabilidad predicha vs. tasa observada.
    """
    bins = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(y_proba, bins) - 1, 0, n_bins - 1)
    df = pd.DataFrame({"y": y_true, "p": y_proba, "bin": idx})
    res = (df.groupby("bin")
             .agg(p_predicha=("p", "mean"),
                  p_observada=("y", "mean"),
                  n=("y", "size"))
             .reset_index(drop=True))
    return res


def reporte_metricas(y_true: np.ndarray, y_proba: np.ndarray, label: str) -> dict:
    return {
        "modelo": label,
        "n": int(len(y_true)),
        "tasa_real": float(np.mean(y_true)),
        "brier": float(brier_score_loss(y_true, y_proba)),
        "auc": float(roc_auc_score(y_true, y_proba)),
    }
