# Olist no tiene clientes: tiene compradores de una vez

> El 97% de los clientes del marketplace brasileño Olist compran una sola vez. Modelar reactivación masiva no salva el negocio — los datos dicen que el problema es estructural, no de campañas.

**Live demo:** https://darioomar-olist.streamlit.app/ (3 tabs interactivas: cohortes, segmentos + simulador, forecast)

![Banner](outputs/banner.png)

## Resumen

Analicé el dataset público de Olist (~100k pedidos, 2016-2018, Brasil) para entender por qué la retención de clientes es prácticamente nula y si vale la pena invertir en reactivación. Construí cohortes mensuales, segmentación RFM con K-Means, un modelo logístico de probabilidad de segundo pedido con split temporal estricto y un forecast de demanda comparando Prophet contra SARIMA. La conclusión incomoda: con AUC 0.58 en test, el dinero no debe ir a email blast. Debe ir a reducir tiempo de entrega y mejorar el rating del primer pedido — los dos predictores que sí mueven la aguja.

## La pregunta

Olist publica datos de 99,441 pedidos entre septiembre 2016 y octubre 2018. La hipótesis fácil de portafolio es "miren qué bien venden los relojes" o "hagan más email marketing y suban la retención". Yo quise responder algo más útil para un growth manager: si solo 3% de los clientes vuelve, ¿es el problema rescatable o estructural? Y si es rescatable, ¿en qué segmento gastaría yo el siguiente real?

La métrica de éxito que me puse fue identificar al menos 2 segmentos con tasa de segundo pedido superior a 2x el promedio, y cuantificar la oportunidad real (no la teórica) con un modelo de probabilidad calibrado.

## Datos

[Olist Brazilian E-Commerce Public Dataset (Kaggle)](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce). 8 tablas relacionales, ~50 MB. Cubre 99,441 pedidos, 93,350 clientes únicos y R$ 13.2M en revenue total.

Limitaciones que documenté desde el principio:
- Olist es marketplace, no retailer directo. El cliente "pertenece" más al seller que a la plataforma — eso explica parte estructural del problema de retención.
- `customer_unique_id` vs. `customer_id`: si agrupas mal, obtienes la falsa conclusión de que el 100% compra una sola vez por construcción. Es la trampa más común con este dataset.
- Reviews están sesgados a extremos (1 y 5 estrellas) — clásico problema de selección de respuesta.

## Stack

Python 3.10, pandas, numpy, scikit-learn (K-Means, HistGradientBoosting, permutation_importance), statsmodels (logit + SARIMA), prophet, matplotlib, seaborn, duckdb, pyarrow.

## Metodología

El proyecto está dividido en cuatro notebooks que corren en secuencia. Cada uno parte de los parquets que dejó el anterior — no hay que rerunear desde cero para iterar.

**01 Limpieza y EDA**: cargué las 8 tablas, validé integridad referencial, filtré pedidos `delivered`, construí dos tablas maestras (por pedido y por cliente) y traduje las categorías a español. La decisión más importante fue usar `customer_unique_id` como llave de cliente desde el principio para evitar la trampa clásica.

**02 Cohortes y RFM**: matriz de cohortes mensuales con heatmap, cálculo de RFM por cliente y K-Means con k validado por elbow y silhouette. El silhouette baja monotónico — los segmentos no están bien separados porque la base es muy homogénea. Elegí k=4 por interpretabilidad, no por estadística.

**03 Modelo de segundo pedido**: feature engineering del primer pedido, split estrictamente temporal en 2017-12-10, regresión logística (statsmodels) y HistGradientBoosting (sklearn) como benchmark. Métricas: Brier score y AUC en test, calibración con reliability plot y lift curve para decisión operativa.

**04 Forecast**: serie diaria de pedidos, comparación de Prophet con festivos comerciales brasileños contra SARIMA(1,1,1)(1,1,1,7). Métricas MAPE/MAE/RMSE en test, ganador reentrenado con la serie completa para proyectar 28 días adelante.

## Hallazgos

**1. La retención es estructural, no táctica.** El heatmap de cohortes es uniforme: todas las cohortes pierden ~98% en el primer mes y casi nadie regresa. No hay cohorte heroica, no hay aprendizaje del marketplace, no hay efecto Black Friday rescatable. Esto descarta el discurso fácil de "más email marketing arregla esto".

**2. Cuatro segmentos, uno solo defendible para reactivar.** Recompradores (3% de clientes, 5.5% del revenue) son 1.8x su peso — vale la pena protegerlos, no rescatarlos. Recientes alto valor (32k clientes, 61.5% del revenue actual) son el único caso de negocio defendible para email. Recientes bajo valor y dormidos son donde el negocio quema dinero.

**3. El modelo logístico vence al gradient boosting en honestidad.** Ambos dieron Brier 0.0296 en test, pero el GBM se sobreajustó (AUC train 0.79 → test 0.58). La señal es lineal y débil. AUC test = 0.577. Para producción recomendaría logística — interpretable y tan precisa como el complejo.

**4. Tiempo de entrega es el predictor que importa.** El rating promedio se desploma de 4.5 a 2.0 cuando la entrega pasa de 21 días. En el modelo, `log_dias_entrega` tiene coeficiente negativo significativo y `cuotas_max` positivo (pagar a cuotas predice volver — proxy de cliente más estable). Las categorías recurrentes (cama-mesa-baño, deportes-ocio, salud-belleza) duplican las odds de recompra.

**5. Prophet ganó al forecast por 32% en RMSE** (68 vs 99). La razón: maneja los festivos comerciales (Black Friday, día de las madres) como eventos discretos, mientras SARIMA solo ve la estacionalidad semanal. Forecast a 28 días: 5,187 pedidos esperados, banda IC 80% de [3,472 - 6,939].

## Visualizaciones

Las 13 figuras del proyecto están en `outputs/figs/`. Las cuatro que cuentan la historia completa:

- `04_rating_vs_entrega.png` — el acantilado en rating cuando la entrega pasa de 21 días.
- `05_cohortes_heatmap.png` — el heatmap uniformemente plano que demuestra que el problema es estructural.
- `10_lift_curve.png` — top 20% de clientes captura 30% del comportamiento de segundo pedido. Lift 1.5x — útil pero no milagroso.
- `13_forecast_28dias.png` — proyección con bandas anchas, honesta sobre la incertidumbre real.

## Reproducir

```bash
git clone https://github.com/darioomar-blip/olist-retencion.git
cd olist-retencion
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Bajar los 8 CSVs de Kaggle a data/raw/
# https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce

# Correr los 4 notebooks en orden
jupyter notebook notebooks/
```

End-to-end completo (los cuatro notebooks) corre en ~34 segundos en una laptop normal.

## Estructura del repo

```
olist-retencion/
├── app.py                (dashboard Streamlit, deploy en share.streamlit.io)
├── data/
│   ├── raw/              (no commiteado, instrucciones arriba)
│   └── processed/        (parquets, consumidos por la app)
├── notebooks/
│   ├── 01_limpieza_y_eda.ipynb
│   ├── 02_cohortes_y_rfm.ipynb
│   ├── 03_modelo_segundo_pedido.ipynb
│   ├── 04_forecast.ipynb
│   └── build_nb*.py      (constructores reproducibles de cada notebook)
├── src/
│   ├── data_loader.py    (carga las 8 tablas con tipos correctos)
│   ├── cohort.py         (matriz de cohortes)
│   ├── rfm.py            (RFM + K-Means con validación de k)
│   ├── modelo.py         (features, split temporal, métricas)
│   └── forecast.py       (serie diaria, MAPE/RMSE, festivos BR)
├── outputs/
│   ├── figs/             (13 PNG)
│   ├── tables/           (5 CSV: métricas, coeficientes, forecast)
│   └── banner.png        (imagen del post)
├── .streamlit/config.toml
└── requirements.txt
```

Para correr el dashboard local:
```bash
streamlit run app.py
```

## Qué aprendí

Lo más útil del proyecto no fue una técnica, fue una decisión de comunicación. La trampa de portafolio en datasets como Olist es contar la historia fácil ("hay que reactivar a estos clientes"). Decir que NO con un modelo bien calibrado detrás es más difícil y más valioso. AUC 0.58 no es un mal modelo — es la realidad del problema, y reportarlo así separa un análisis serio de uno fantasioso.

A nivel técnico, dos sorpresas. Una, que el GBM no le ganó a la logística en test — la señal es lineal y aditiva, no hay interacciones mágicas escondidas. Dos, que SARIMA perdió contra Prophet por 32% en RMSE solo por no modelar Black Friday como evento discreto. Las pequeñas decisiones de modelado (qué incluyes como holiday, qué split temporal usas, qué métrica reportas como principal) pesan más que la elección del algoritmo.

Lo que se me resistió: el nombrador post-hoc de los segmentos K-Means se rompió en el primer intento porque usé umbrales arbitrarios que dejaron una cubeta vacía. Lo arreglé con reglas mutuamente excluyentes basadas en el comportamiento real del cluster. Lección: cuando dependes de un modelo que cambia con el random_state, el código que lo interpreta tiene que ser robusto a esa variación.

## Próximos pasos

Con más tiempo extendería tres cosas. Análisis NLP sobre los reviews en portugués para entender qué se queja la gente que no vuelve. Choropleth a nivel código postal usando la tabla `geolocation` (no la tuve disponible en el mirror público). Y experimentación: un diseño A/B sobre "qué pasaría si reduces tiempo prometido en 3 días" — el dato del modelo sugiere que sería el lever con mejor ROI, pero hace falta verificarlo con un test real.

## Contacto

Dario Omar — [LinkedIn](https://www.linkedin.com/) · darioomar@icloud.com

---

*Proyecto del portafolio personal. Tercero de la serie. Los anteriores son sobre fútbol (Mundial 2026) y brecha salarial en México (microdatos ENOE).*
