"""
Utilidades para el notebook 04 — serie diaria de pedidos y métricas de forecast.
"""
from __future__ import annotations
import pandas as pd
import numpy as np


def serie_diaria_pedidos(om: pd.DataFrame,
                         fecha_col: str = "order_purchase_timestamp") -> pd.DataFrame:
    """Cuenta pedidos por día. Rellena días sin pedidos con 0."""
    s = (om.assign(fecha=lambda d: d[fecha_col].dt.floor("D"))
           .groupby("fecha").size().rename("pedidos"))
    full_idx = pd.date_range(s.index.min(), s.index.max(), freq="D")
    s = s.reindex(full_idx, fill_value=0)
    s.index.name = "fecha"
    return s.reset_index()


def metricas(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """MAPE, MAE, RMSE — las que un PM quiere ver."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    err = y_pred - y_true
    mask = y_true > 0
    mape = float(np.mean(np.abs(err[mask] / y_true[mask])) * 100) if mask.any() else np.nan
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    return {"MAPE_%": mape, "MAE": mae, "RMSE": rmse, "n": int(len(y_true))}


def festivos_brasil_olist() -> pd.DataFrame:
    """Festividades comerciales relevantes en el periodo del dataset."""
    df = pd.DataFrame({
        "ds": pd.to_datetime([
            "2016-11-25",  # Black Friday 2016
            "2017-11-24",  # Black Friday 2017
            "2018-11-23",  # Black Friday 2018 (fuera del rango, lo dejo por si extiendo)
            "2017-05-14",  # Día de las madres BR 2017
            "2018-05-13",  # Día de las madres BR 2018
            "2017-08-13",  # Día del padre BR 2017
            "2018-08-12",  # Día del padre BR 2018
            "2017-06-12",  # Día de los enamorados BR 2017
            "2018-06-12",  # Día de los enamorados BR 2018
            "2016-12-25", "2017-12-25", "2018-12-25",  # Navidad
        ]),
    })
    df["holiday"] = "comercial_br"
    df["lower_window"] = -3
    df["upper_window"] = 1
    return df
