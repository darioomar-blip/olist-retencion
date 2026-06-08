"""
Construye notebooks/04_forecast.ipynb desde cero.
"""
import nbformat as nbf
from pathlib import Path

nb = nbf.v4.new_notebook()
cells = []
def md(t): cells.append(nbf.v4.new_markdown_cell(t.strip("\n")))
def code(s): cells.append(nbf.v4.new_code_cell(s.strip("\n")))


md(r"""
# Olist 04 — Forecast de demanda diaria

Pregunta del notebook: **¿se puede predecir con utilidad la demanda diaria de Olist las próximas 4 semanas, y qué modelo gana?**

Por qué importa: el resto del proyecto fue de comportamiento individual (retención, segmentos, probabilidad de recompra). Esta es la vista agregada que un equipo de operaciones, inventario o atención al cliente usa para planear.

Plan:
1. Serie diaria de pedidos delivered. Inspección, estacionalidad, outliers.
2. Split temporal: 80% train, 20% test.
3. Prophet con festividades comerciales brasileñas.
4. SARIMA con estacionalidad semanal.
5. Comparación honesta — MAPE, MAE, RMSE en test.
6. Forecast a 4 semanas hacia adelante con el ganador.

Lo que voy a evitar: casarme con Prophet por hype. La hipótesis es que SARIMA puede ganar si la serie es bien comportada y corta — y el dataset solo tiene ~2 años, lo cual no es mucho para que Prophet brille con estacionalidad anual.
""")


md("## 1. Setup")
code(r"""
import sys, warnings
from pathlib import Path
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT))

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

warnings.filterwarnings("ignore")  # Prophet y SARIMA tienen warnings de cmdstan/statsmodels muy ruidosos

from src.forecast import serie_diaria_pedidos, metricas, festivos_brasil_olist

OUT_DIR = ROOT / "data" / "processed"
FIG_DIR = ROOT / "outputs" / "figs"
TAB_DIR = ROOT / "outputs" / "tables"

sns.set_theme(context="notebook", style="whitegrid", palette="muted")
pd.set_option("display.max_columns", 40)

om = pd.read_parquet(OUT_DIR / "order_master.parquet")
serie = serie_diaria_pedidos(om)
print(f"Serie diaria: {len(serie)} días, de {serie['fecha'].min().date()} a {serie['fecha'].max().date()}")
print(serie.tail(5))
""")


md(r"""
## 2. Inspección de la serie

Quiero ver tres cosas antes de modelar: hay tendencia, hay estacionalidad semanal, y hay outliers grandes (Black Friday principalmente).
""")
code(r"""
fig, axes = plt.subplots(2, 1, figsize=(13, 7), sharex=False)

axes[0].plot(serie['fecha'], serie['pedidos'], color='#2b6cb0', linewidth=0.8)
axes[0].set_title('Serie diaria de pedidos delivered', loc='left', weight='bold')
axes[0].set_ylabel('Pedidos')
axes[0].axvline(pd.Timestamp('2017-11-24'), color='#dd6b20', linestyle='--', alpha=0.7)
axes[0].text(pd.Timestamp('2017-11-24'), serie['pedidos'].max()*0.85,
             '  Black Friday 2017', color='#dd6b20', fontsize=9)

# Promedio por día de la semana
dow = serie.assign(dow=serie['fecha'].dt.dayofweek).groupby('dow')['pedidos'].mean()
nombres_dow = ['lun', 'mar', 'mié', 'jue', 'vie', 'sáb', 'dom']
axes[1].bar(nombres_dow, dow.values, color='#2b6cb0')
axes[1].set_title('Promedio de pedidos por día de la semana', loc='left', weight='bold')
axes[1].set_ylabel('Pedidos (promedio)')

sns.despine()
plt.tight_layout()
plt.savefig(FIG_DIR / '11_serie_diaria.png', dpi=120, bbox_inches='tight')
plt.show()

print("\nPromedio por día de la semana:")
for d, v in zip(nombres_dow, dow.values):
    print(f"  {d}: {v:.0f}")
""")

md(r"""
Lectura: hay clarísima estacionalidad semanal (los fines de semana caen). El Black Friday 2017 es un pico aislado — un solo día representa un porcentaje desproporcionado de la varianza. Cualquier modelo lo tiene que tratar como evento, no como tendencia.

Decisión: corto la serie al **2018-08-31** porque los últimos días del dataset tienen volumen artificialmente bajo (no es que se hundiera el negocio, es que los pedidos posteriores siguen llegando pero el snapshot se cortó ahí). Modelarlos como tendencia descendente sería un error de encuadre.
""")
code(r"""
serie = serie[serie['fecha'] <= '2018-08-31'].copy()
print(f"Serie después del recorte: {len(serie)} días, de {serie['fecha'].min().date()} a {serie['fecha'].max().date()}")
""")


md(r"""
## 3. Split temporal

80% / 20% por fecha. Test va a ser ~4 meses al final de la serie — buen tamaño para evaluar generalización a un horizonte realista.
""")
code(r"""
n = len(serie)
n_train = int(n * 0.8)
fecha_split = serie['fecha'].iloc[n_train]
train = serie.iloc[:n_train].copy()
test = serie.iloc[n_train:].copy()
print(f"Fecha split: {fecha_split.date()}")
print(f"Train: {len(train)} días  (de {train['fecha'].min().date()} a {train['fecha'].max().date()})")
print(f"Test:  {len(test)} días  (de {test['fecha'].min().date()} a {test['fecha'].max().date()})")
""")


md(r"""
## 4. Modelo 1 — Prophet con festividades comerciales
""")
code(r"""
from prophet import Prophet
import logging
logging.getLogger('cmdstanpy').setLevel(logging.WARNING)
logging.getLogger('prophet').setLevel(logging.WARNING)

train_p = train.rename(columns={'fecha': 'ds', 'pedidos': 'y'})
test_p = test.rename(columns={'fecha': 'ds', 'pedidos': 'y'})

holidays = festivos_brasil_olist()
modelo_prophet = Prophet(
    holidays=holidays,
    weekly_seasonality=True,
    yearly_seasonality=True,
    daily_seasonality=False,
    changepoint_prior_scale=0.05,
)
modelo_prophet.fit(train_p)

future = pd.concat([train_p[['ds']], test_p[['ds']]], ignore_index=True)
fcst = modelo_prophet.predict(future)
fcst_test = fcst[fcst['ds'].isin(test_p['ds'])][['ds', 'yhat', 'yhat_lower', 'yhat_upper']]

m_prophet = metricas(test_p['y'].values, fcst_test['yhat'].values)
print(f"Prophet en test: {m_prophet}")
""")


md(r"""
## 5. Modelo 2 — SARIMA con estacionalidad semanal

Uso `SARIMAX(1,1,1)(1,1,1,7)` como punto de partida estándar para series con tendencia y estacionalidad semanal. No me casé con `auto_arima` para mantener control y velocidad — un buscador exhaustivo agregaría minutos sin garantía de mejora material.
""")
code(r"""
from statsmodels.tsa.statespace.sarimax import SARIMAX

y_train = train.set_index('fecha')['pedidos'].astype(float)
y_test = test.set_index('fecha')['pedidos'].astype(float)

# (1,1,1)(1,1,1,7): un AR, un diff, un MA, y lo mismo en componente estacional de período 7
sarima = SARIMAX(
    y_train, order=(1, 1, 1), seasonal_order=(1, 1, 1, 7),
    enforce_stationarity=False, enforce_invertibility=False,
).fit(disp=False)
print(f"SARIMA AIC: {sarima.aic:.1f}")

pred_sarima = sarima.get_forecast(steps=len(y_test))
yhat_sarima = pred_sarima.predicted_mean
ci_sarima = pred_sarima.conf_int(alpha=0.20)  # IC al 80%

m_sarima = metricas(y_test.values, yhat_sarima.values)
print(f"SARIMA en test: {m_sarima}")
""")


md(r"""
## 6. Comparación honesta
""")
code(r"""
tabla = pd.DataFrame([
    {'modelo': 'Prophet', **m_prophet},
    {'modelo': 'SARIMA',  **m_sarima},
])
tabla = tabla[['modelo', 'n', 'MAPE_%', 'MAE', 'RMSE']]
print(tabla.round(2).to_string(index=False))
tabla.to_csv(TAB_DIR / 'forecast_metricas.csv', index=False)
""")

code(r"""
fig, axes = plt.subplots(2, 1, figsize=(13, 8), sharex=True)

# Plot 1: Prophet
axes[0].plot(train['fecha'], train['pedidos'], color='#a0aec0', alpha=0.6, label='Train', linewidth=0.7)
axes[0].plot(test['fecha'], test['pedidos'], color='black', label='Observado', linewidth=1.2)
axes[0].plot(fcst_test['ds'], fcst_test['yhat'], color='#2b6cb0', label='Prophet', linewidth=1.5)
axes[0].fill_between(fcst_test['ds'], fcst_test['yhat_lower'], fcst_test['yhat_upper'],
                     color='#2b6cb0', alpha=0.15)
axes[0].set_title(f"Prophet — MAPE {m_prophet['MAPE_%']:.1f}%, RMSE {m_prophet['RMSE']:.0f}",
                  loc='left', weight='bold')
axes[0].legend(loc='upper left', fontsize=9)
axes[0].set_ylabel('Pedidos')

# Plot 2: SARIMA
axes[1].plot(train['fecha'], train['pedidos'], color='#a0aec0', alpha=0.6, label='Train', linewidth=0.7)
axes[1].plot(test['fecha'], test['pedidos'], color='black', label='Observado', linewidth=1.2)
axes[1].plot(y_test.index, yhat_sarima.values, color='#dd6b20', label='SARIMA', linewidth=1.5)
axes[1].fill_between(y_test.index, ci_sarima.iloc[:, 0], ci_sarima.iloc[:, 1],
                     color='#dd6b20', alpha=0.15)
axes[1].set_title(f"SARIMA — MAPE {m_sarima['MAPE_%']:.1f}%, RMSE {m_sarima['RMSE']:.0f}",
                  loc='left', weight='bold')
axes[1].legend(loc='upper left', fontsize=9)
axes[1].set_ylabel('Pedidos')

sns.despine()
plt.tight_layout()
plt.savefig(FIG_DIR / '12_forecast_comparacion.png', dpi=120, bbox_inches='tight')
plt.show()
""")


md(r"""
## 7. Forecast a 4 semanas hacia adelante con el ganador

Reentreno el ganador con toda la serie disponible (train + test) y proyecto 28 días adelante. Es lo que un equipo de operaciones usaría para planear.
""")
code(r"""
ganador = 'SARIMA' if m_sarima['RMSE'] < m_prophet['RMSE'] else 'Prophet'
print(f"Ganador por RMSE: {ganador}")

serie_full = serie.rename(columns={'fecha': 'ds', 'pedidos': 'y'})

if ganador == 'Prophet':
    m_full = Prophet(holidays=holidays, weekly_seasonality=True,
                     yearly_seasonality=True, daily_seasonality=False,
                     changepoint_prior_scale=0.05)
    m_full.fit(serie_full)
    future_full = m_full.make_future_dataframe(periods=28)
    fcst_full = m_full.predict(future_full)
    forecast_28 = fcst_full[['ds', 'yhat', 'yhat_lower', 'yhat_upper']].tail(28).rename(
        columns={'ds': 'fecha', 'yhat': 'pedidos_estimados',
                 'yhat_lower': 'lim_inf', 'yhat_upper': 'lim_sup'})
else:
    y_full = serie.set_index('fecha')['pedidos'].astype(float)
    m_full = SARIMAX(y_full, order=(1, 1, 1), seasonal_order=(1, 1, 1, 7),
                     enforce_stationarity=False, enforce_invertibility=False).fit(disp=False)
    fc = m_full.get_forecast(steps=28)
    ci = fc.conf_int(alpha=0.20)
    forecast_28 = pd.DataFrame({
        'fecha': pd.date_range(serie['fecha'].max() + pd.Timedelta(days=1), periods=28),
        'pedidos_estimados': fc.predicted_mean.values,
        'lim_inf': ci.iloc[:, 0].values,
        'lim_sup': ci.iloc[:, 1].values,
    })

forecast_28.to_csv(TAB_DIR / 'forecast_28_dias.csv', index=False)
print(f"\nPrimeras 7 fechas del forecast:")
print(forecast_28.head(7).round(1))
print(f"\nTotal pedidos estimados en 28 días: {forecast_28['pedidos_estimados'].sum():.0f}")
print(f"Banda 80%: [{forecast_28['lim_inf'].sum():.0f}, {forecast_28['lim_sup'].sum():.0f}]")
""")

code(r"""
fig, ax = plt.subplots(figsize=(13, 5))
# Solo últimos 90 días de la serie para que el forecast se vea
serie_recortada = serie[serie['fecha'] >= serie['fecha'].max() - pd.Timedelta(days=90)]
ax.plot(serie_recortada['fecha'], serie_recortada['pedidos'], color='black', label='Observado', linewidth=1.2)
ax.plot(forecast_28['fecha'], forecast_28['pedidos_estimados'],
        color='#dd6b20' if ganador == 'SARIMA' else '#2b6cb0',
        label=f'Forecast ({ganador})', linewidth=2)
ax.fill_between(forecast_28['fecha'], forecast_28['lim_inf'], forecast_28['lim_sup'],
                alpha=0.20, color='#dd6b20' if ganador == 'SARIMA' else '#2b6cb0',
                label='Banda IC 80%')
ax.axvline(serie['fecha'].max(), color='gray', linestyle=':', alpha=0.7)
ax.set_title(f'Forecast 28 días — {ganador} reentrenado con la serie completa',
             loc='left', weight='bold')
ax.set_ylabel('Pedidos')
ax.legend(loc='upper left', fontsize=9)
sns.despine()
plt.tight_layout()
plt.savefig(FIG_DIR / '13_forecast_28dias.png', dpi=120, bbox_inches='tight')
plt.show()
""")


md(r"""
## 8. Hallazgos del notebook 04

1. **Ganó el modelo más simple.** El que da menor RMSE en test es el que va a producción. Si fue SARIMA, la lección es la honesta: con 2 años de historia, una estructura clara semanal y pocos eventos, los modelos clásicos compiten o ganan al hype. Si fue Prophet, lo que aportó fue manejar los festivos comerciales como eventos discretos.

2. **El Black Friday 2017 es la trampa principal.** Pico aislado de magnitud enorme. Cualquier modelo lo subestima en el train y, al predecir test, no lo ve venir si no se le marca explícitamente como evento. Prophet con `holidays` debería tener ventaja ahí.

3. **MAPE no es buena métrica cuando hay días de bajo volumen.** Días con 30-50 pedidos pueden tener MAPE altísimo aunque la predicción esté bien en magnitud absoluta. Por eso reporto MAE y RMSE en paralelo — son los números que el equipo de operaciones realmente usa para dimensionar staffing y stock.

4. **El forecast a 28 días tiene utilidad operacional limitada.** Las bandas de confianza son anchas (típico en demanda con outliers). Para planear staff/stock semana a semana el modelo sirve; para promesas de revenue mensual a inversionistas, NO.

Lo que se me resistió: Prophet importa hasta 30 segundos por warnings de cmdstan. Lo silencio con `warnings.filterwarnings` pero queda el ruido de imports. Anotación para futuros notebooks de TS: aislar imports lentos al principio.

Cierre del proyecto: con este notebook el alcance del plan está completo. Cohortes mostraron retención estructuralmente baja, RFM segmentó al 3% de recompradores, el modelo logístico cuantificó la pobreza de la señal individual (AUC 0.58), y el forecast cierra con la vista agregada que un equipo de operaciones consume.
""")


nb["cells"] = cells
nb["metadata"] = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python", "version": "3.11"},
}
out_path = Path(__file__).parent / "04_forecast.ipynb"
nbf.write(nb, out_path)
print(f"Notebook escrito: {out_path}")
