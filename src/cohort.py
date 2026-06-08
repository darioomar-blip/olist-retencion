"""
Cohortes mensuales de retención para Olist (o cualquier transaccional).

Función principal: matriz_cohorte(orders_df, customer_col, fecha_col).
Devuelve dos matrices:
  - n_clientes:  conteo absoluto por cohorte × mes_offset
  - retencion:   % vs. el tamaño inicial de cada cohorte (col 0 = 100%)
"""
from __future__ import annotations
import pandas as pd
import numpy as np


def matriz_cohorte(
    orders: pd.DataFrame,
    customer_col: str = "customer_unique_id",
    fecha_col: str = "order_purchase_timestamp",
    freq: str = "M",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Construye matriz de cohortes de retención.

    Parámetros
    ----------
    orders : DataFrame con (al menos) customer_col y fecha_col
    customer_col : llave de cliente (debe ser la identidad real, no la transaccional)
    fecha_col : columna datetime con la fecha del pedido
    freq : granularidad de las cohortes ('M' = mensual)

    Devuelve
    --------
    n_clientes : DataFrame con clientes activos por cohorte × offset
    retencion  : DataFrame con % vs. tamaño inicial de cohorte
    """
    df = orders[[customer_col, fecha_col]].dropna().copy()
    df["mes"] = df[fecha_col].dt.to_period(freq)

    # mes_cohorte = primer mes de actividad del cliente
    primer = df.groupby(customer_col)["mes"].min().rename("mes_cohorte")
    df = df.merge(primer, on=customer_col, how="left")

    # offset en meses entre mes actual y mes de cohorte
    df["offset"] = (df["mes"] - df["mes_cohorte"]).apply(lambda p: p.n)

    # clientes únicos por cohorte × offset
    n = (df.groupby(["mes_cohorte", "offset"])[customer_col]
           .nunique()
           .unstack(fill_value=0)
           .sort_index())

    # retención = división por el tamaño de la cohorte (offset 0)
    tamaño_cohorte = n.iloc[:, 0]
    retencion = n.div(tamaño_cohorte, axis=0) * 100

    return n, retencion
