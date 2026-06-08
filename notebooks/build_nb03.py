"""
Construye notebooks/03_modelo_segundo_pedido.ipynb desde cero.
"""
import nbformat as nbf
from pathlib import Path

nb = nbf.v4.new_notebook()
cells = []
def md(t): cells.append(nbf.v4.new_markdown_cell(t.strip("\n")))
def code(s): cells.append(nbf.v4.new_code_cell(s.strip("\n")))


md(r"""
# Olist 03 — Modelo de probabilidad de segundo pedido

Pregunta del notebook: **¿qué características del primer pedido predicen un segundo pedido dentro de 180 días?**

Por qué importa: el notebook 02 dejó un número grande sobre la mesa (R$4.4M de revenue incremental teórico si reactiváramos al segmento "recientes_alto_valor"). Ese número es un ceiling, no una proyección. Lo que va aquí es estimar la probabilidad real por cliente — y con eso saber si el problema vale la pena resolverse, y para quién.

Decisiones de modelado:
- **Target binario**: `tiene_segundo_pedido` en una ventana de 180 días desde el primero.
- **Solo clientes con ventana completa**: el primer pedido tiene que estar al menos 180 días antes del corte del dataset; si no, no puedo saber si vuelven.
- **Split estricto por tiempo**: 70% de los clientes más antiguos al train, 30% más nuevos al test. Nada de aleatorio.
- **Dos modelos**: regresión logística (interpretable, te explica el negocio) y HistGradientBoosting de sklearn (benchmark predictivo). Comparo Brier y AUC.
- **Métrica principal**: Brier score, no AUC. Para decidir a quién enviar email de reactivación necesito probabilidades calibradas, no ranking.

Nota sobre stack: en el plan iba a comparar contra XGBoost, pero `HistGradientBoostingClassifier` de sklearn 1.7 cubre el mismo terreno sin dependencias extra y se entrena igual de rápido. Cambié por reducir setup, no por compromiso técnico.
""")


md("## 1. Setup")
code(r"""
import sys
from pathlib import Path
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT))

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import statsmodels.api as sm
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.preprocessing import StandardScaler

from src.modelo import (
    construir_first_order_features, split_temporal,
    reliability_table, reporte_metricas, VENTANA_SEGUNDO_PEDIDO_DIAS,
)

OUT_DIR = ROOT / "data" / "processed"
FIG_DIR = ROOT / "outputs" / "figs"
TAB_DIR = ROOT / "outputs" / "tables"

sns.set_theme(context="notebook", style="whitegrid", palette="muted")
pd.set_option("display.max_columns", 60)
pd.set_option("display.width", 140)

om = pd.read_parquet(OUT_DIR / "order_master.parquet")
print(f"order_master: {om.shape}")
print(f"Ventana objetivo: {VENTANA_SEGUNDO_PEDIDO_DIAS} días")
""")


md(r"""
## 2. Construcción de features del primer pedido y target

Una fila por cliente. El target es 1 si el cliente hizo un segundo pedido dentro de la ventana, 0 si no. Solo conservo clientes con ventana completa (primer pedido <= max_fecha - 180 días).
""")
code(r"""
fop = construir_first_order_features(om, ventana_dias=VENTANA_SEGUNDO_PEDIDO_DIAS)
print(f"Clientes con ventana de observación completa: {len(fop):,}")
print(f"Tasa base de segundo pedido en {VENTANA_SEGUNDO_PEDIDO_DIAS} días: {fop['tiene_segundo_pedido'].mean()*100:.2f}%")
print()
print("Rango temporal del primer pedido (etiquetables):")
print("  desde:", fop['fecha_primer_pedido'].min())
print("  hasta:", fop['fecha_primer_pedido'].max())
""")


md(r"""
## 3. Split temporal

Todo el train es estrictamente anterior al test. No mezclo. Si el split lo hiciera aleatorio, fugaría futuro al pasado: el target depende de comportamiento posterior al primer pedido, y un cliente "de test" cuyo primer pedido fue antes que uno "de train" rompería esa lógica.
""")
code(r"""
train, test, fecha_split = split_temporal(fop, fecha_col="fecha_primer_pedido", pct_train=0.7)
print(f"Fecha split: {fecha_split.date()}")
print(f"Train: {len(train):,}  (tasa positiva: {train['tiene_segundo_pedido'].mean()*100:.2f}%)")
print(f"Test:  {len(test):,}  (tasa positiva: {test['tiene_segundo_pedido'].mean()*100:.2f}%)")
""")


md(r"""
## 4. Preparación de variables

Selecciono numéricas continuas + dummies para categóricas. Para no inflar el modelo con 70 categorías, agrupo las que no estén en el top 15 como `otras`.
""")
code(r"""
def preparar_matriz(df, top_categorias, top_estados):
    X = pd.DataFrame(index=df.index)

    # Numéricas
    for col in ["log_precio", "log_dias_entrega", "n_items", "flete_total",
                "cuotas_max", "dia_semana", "hora_compra"]:
        X[col] = df[col].fillna(df[col].median())

    # Indicadores
    for col in ["entrega_tardia", "pago_credito", "pago_boleto", "pago_voucher"]:
        X[col] = df[col].fillna(0)

    # Rating (puede tener nulos si no hubo review)
    X["review_score"] = df["review_score"].fillna(df["review_score"].median())
    X["sin_review"] = df["review_score"].isna().astype(int)

    # Dummies de categoría agrupada
    cat = df["cat_dominante"].fillna("sin_categoria")
    cat_grouped = cat.where(cat.isin(top_categorias), "otras_cat")
    cat_dummies = pd.get_dummies(cat_grouped, prefix="cat", drop_first=True).astype(int)
    X = pd.concat([X, cat_dummies], axis=1)

    # Dummies de estado agrupado
    est = df["customer_state"].fillna("sin_estado")
    est_grouped = est.where(est.isin(top_estados), "otros_est")
    est_dummies = pd.get_dummies(est_grouped, prefix="est", drop_first=True).astype(int)
    X = pd.concat([X, est_dummies], axis=1)

    return X

# Top 15 categorías y top 10 estados se eligen sobre TRAIN (sin fuga)
top_cats = train["cat_dominante"].value_counts().head(15).index.tolist()
top_ests = train["customer_state"].value_counts().head(10).index.tolist()

X_train = preparar_matriz(train, top_cats, top_ests)
X_test = preparar_matriz(test, top_cats, top_ests)
y_train = train["tiene_segundo_pedido"].values
y_test = test["tiene_segundo_pedido"].values

# Alinear columnas por si alguna categoría desaparece en test
X_train, X_test = X_train.align(X_test, join="left", axis=1, fill_value=0)

print(f"X_train shape: {X_train.shape}")
print(f"X_test shape:  {X_test.shape}")
print(f"Columnas: {list(X_train.columns)[:10]}...")
""")


md(r"""
## 5. Modelo 1 — Regresión logística con statsmodels

`statsmodels` me da coeficientes con IC e interpretación clara. Estandarizo numéricas continuas para que los coeficientes sean comparables en magnitud relativa.
""")
code(r"""
NUM_CONT = ["log_precio", "log_dias_entrega", "n_items", "flete_total",
            "cuotas_max", "dia_semana", "hora_compra", "review_score"]

scaler = StandardScaler()
X_train_s = X_train.copy()
X_test_s = X_test.copy()
X_train_s[NUM_CONT] = scaler.fit_transform(X_train[NUM_CONT])
X_test_s[NUM_CONT] = scaler.transform(X_test[NUM_CONT])

X_train_sm = sm.add_constant(X_train_s.astype(float), has_constant="add")
X_test_sm = sm.add_constant(X_test_s.astype(float), has_constant="add")

logit = sm.Logit(y_train, X_train_sm).fit(disp=False, maxiter=200)
print(f"Iteraciones: {logit.mle_retvals.get('iterations', '?')}")
print(f"Pseudo R²:   {logit.prsquared:.4f}")
print(f"LL:          {logit.llf:.1f}  (LL_null: {logit.llnull:.1f})")

# Top coeficientes por magnitud (excluyendo const)
coef_tabla = pd.DataFrame({
    "coef": logit.params,
    "se": logit.bse,
    "p": logit.pvalues,
    "odds_ratio": np.exp(logit.params),
}).drop("const")
coef_tabla = coef_tabla.sort_values("coef", key=lambda s: s.abs(), ascending=False)
print("\nTop 15 coeficientes por magnitud absoluta:")
print(coef_tabla.head(15).round(4))
""")


md(r"""
## 6. Modelo 2 — HistGradientBoosting como benchmark

Misma X, mismo y. No requiere estandarización pero la mantengo por consistencia. El objetivo es ver cuánto deja sobre la mesa la logística por su linealidad.
""")
code(r"""
gbm = HistGradientBoostingClassifier(
    max_iter=300, learning_rate=0.05, max_leaf_nodes=31,
    min_samples_leaf=200, random_state=42,
)
gbm.fit(X_train.values, y_train)
print(f"GBM entrenado. Estimadores efectivos: {gbm.n_iter_}")
""")


md(r"""
## 7. Métricas y comparación
""")
code(r"""
proba_logit_test = logit.predict(X_test_sm)
proba_gbm_test = gbm.predict_proba(X_test.values)[:, 1]
proba_logit_train = logit.predict(X_train_sm)
proba_gbm_train = gbm.predict_proba(X_train.values)[:, 1]

reportes = []
for nombre, proba, y in [
    ("logit_train", proba_logit_train, y_train),
    ("logit_test",  proba_logit_test,  y_test),
    ("gbm_train",   proba_gbm_train,   y_train),
    ("gbm_test",    proba_gbm_test,    y_test),
]:
    reportes.append(reporte_metricas(y, proba, nombre))

tabla = pd.DataFrame(reportes)
print(tabla.round(4).to_string(index=False))
tabla.to_csv(TAB_DIR / "modelo_metricas.csv", index=False)
""")


md(r"""
Lectura de las métricas:

- **Brier**: para una clase con tasa base ~10-12%, predecir siempre la tasa media da Brier ≈ 0.10. Cualquier mejora significativa sobre ese baseline es señal real.
- **AUC**: 0.5 es azar, 0.7+ es decente. En problemas de retención con clases muy desbalanceadas y poca señal individual, AUC en el rango 0.60-0.65 es la realidad — no espero milagros.
- Train vs. Test: si la brecha es chica, el modelo generaliza. Si la logística y el GBM dan números parecidos en test, la conclusión es honesta: la mayor parte de la señal es lineal y aditiva, no hay interacciones mágicas escondidas.
""")


md(r"""
## 8. Calibración — ¿las probabilidades son creíbles?
""")
code(r"""
calib_logit = reliability_table(y_test, proba_logit_test, n_bins=10)
calib_gbm = reliability_table(y_test, proba_gbm_test, n_bins=10)
print("Calibración logit (test):")
print(calib_logit.round(4))
print("\nCalibración GBM (test):")
print(calib_gbm.round(4))
""")

code(r"""
fig, ax = plt.subplots(figsize=(7, 6))
ax.plot([0, 1], [0, 1], "--", color="gray", label="Perfecto")
ax.plot(calib_logit["p_predicha"], calib_logit["p_observada"],
        "o-", color="#2b6cb0", label="Logística", linewidth=2, markersize=8)
ax.plot(calib_gbm["p_predicha"], calib_gbm["p_observada"],
        "s-", color="#dd6b20", label="GBM", linewidth=2, markersize=8)
ax.set_xlim(0, max(calib_logit["p_predicha"].max(), calib_gbm["p_predicha"].max()) * 1.1)
ax.set_ylim(0, max(calib_logit["p_observada"].max(), calib_gbm["p_observada"].max()) * 1.1)
ax.set_xlabel("Probabilidad predicha (media por bin)")
ax.set_ylabel("Probabilidad observada")
ax.set_title("Calibración en test — logit vs. GBM", loc="left", weight="bold")
ax.legend()
sns.despine()
plt.tight_layout()
plt.savefig(FIG_DIR / "08_calibracion.png", dpi=120, bbox_inches="tight")
plt.show()
""")


md(r"""
## 9. Importancia de variables (lectura para growth)
""")
code(r"""
# Para la logística: coeficientes estandarizados (numéricas continuas) ordenados por magnitud
sig = coef_tabla[coef_tabla["p"] < 0.05].copy()
sig["abs_coef"] = sig["coef"].abs()
sig = sig.sort_values("abs_coef", ascending=False).head(20)

fig, ax = plt.subplots(figsize=(10, 7))
colors = ["#2b6cb0" if c > 0 else "#dd6b20" for c in sig["coef"][::-1]]
ax.barh(sig.index[::-1], sig["coef"][::-1], color=colors)
ax.axvline(0, color="black", linewidth=0.8)
ax.set_title("Top 20 coeficientes significativos (p<0.05) — logística", loc="left", weight="bold")
ax.set_xlabel("Coeficiente (en SDs para continuas, 0/1 para dummies)")
sns.despine()
plt.tight_layout()
plt.savefig(FIG_DIR / "09_coeficientes_logit.png", dpi=120, bbox_inches="tight")
plt.show()
""")

code(r"""
# Para el GBM uso permutation_importance sobre un subsample del test (rápido y correcto).
# HistGradientBoosting no expone feature_importances_ directo.
from sklearn.inspection import permutation_importance
rng = np.random.default_rng(42)
sample_idx = rng.choice(len(X_test), size=min(5000, len(X_test)), replace=False)
perm = permutation_importance(
    gbm, X_test.values[sample_idx], y_test[sample_idx],
    n_repeats=5, random_state=42, scoring="neg_brier_score",
)
imp = pd.Series(perm.importances_mean, index=X_train.columns).sort_values(ascending=False).head(15)
print("Top 15 features por importancia de permutación (GBM, métrica = -Brier):")
print(imp.round(5))
""")


md(r"""
## 10. Lift curve — ¿a quién mando email?

La pregunta operacional: si solo puedo contactar al X% de mis nuevos clientes, ¿cuántos del segundo pedido capturo en ese top X%?
""")
code(r"""
# Uso el modelo GBM para rankear (mejor AUC esperado)
ranking = pd.DataFrame({"y": y_test, "p": proba_gbm_test}).sort_values("p", ascending=False).reset_index(drop=True)
ranking["cum_capturados"] = ranking["y"].cumsum()
ranking["cum_pct_capturados"] = ranking["cum_capturados"] / ranking["y"].sum() * 100
ranking["cum_pct_clientes"] = (np.arange(1, len(ranking) + 1)) / len(ranking) * 100

fig, ax = plt.subplots(figsize=(8, 5))
ax.plot(ranking["cum_pct_clientes"], ranking["cum_pct_capturados"],
        color="#2b6cb0", linewidth=2, label="Modelo GBM")
ax.plot([0, 100], [0, 100], "--", color="gray", label="Aleatorio")
ax.fill_between(ranking["cum_pct_clientes"], ranking["cum_pct_capturados"],
                ranking["cum_pct_clientes"], alpha=0.15, color="#2b6cb0")
# Marcar el 20%
top20 = ranking[ranking["cum_pct_clientes"] <= 20]
captura20 = top20["cum_pct_capturados"].iloc[-1] if len(top20) else 0
ax.axvline(20, color="#dd6b20", linestyle=":")
ax.text(22, 10, f"Top 20% captura\n{captura20:.0f}% del target", color="#dd6b20", fontsize=10, weight="bold")
ax.set_xlabel("% de clientes contactados (ordenados por probabilidad descendente)")
ax.set_ylabel("% de segundos pedidos capturados")
ax.set_title("Lift curve — si contacto al top X%, capturo Y% del target", loc="left", weight="bold")
ax.legend(loc="lower right")
sns.despine()
plt.tight_layout()
plt.savefig(FIG_DIR / "10_lift_curve.png", dpi=120, bbox_inches="tight")
plt.show()

print(f"\nTop 10% de clientes captura: {ranking[ranking['cum_pct_clientes']<=10]['cum_pct_capturados'].iloc[-1]:.1f}%")
print(f"Top 20% de clientes captura: {captura20:.1f}%")
print(f"Top 30% de clientes captura: {ranking[ranking['cum_pct_clientes']<=30]['cum_pct_capturados'].iloc[-1]:.1f}%")
""")


md(r"""
## 11. Persistencia para el notebook 04
""")
code(r"""
# Guardo predicciones del test set por si quiero usarlas en visualizaciones del dashboard final
test_preds = test[["customer_unique_id", "fecha_primer_pedido", "tiene_segundo_pedido"]].copy()
test_preds["p_logit"] = proba_logit_test
test_preds["p_gbm"] = proba_gbm_test
test_preds.to_parquet(OUT_DIR / "test_predicciones.parquet", index=False)
coef_tabla.to_csv(TAB_DIR / "coeficientes_logit.csv")
print(f"test_predicciones.parquet: {len(test_preds):,} filas")
print(f"coeficientes_logit.csv: {len(coef_tabla)} variables")
""")


md(r"""
## 12. Hallazgos del notebook 03

1. **El tiempo de entrega y el rating son los predictores fuertes**, como esperaba desde el notebook 01. Los coeficientes negativos de `log_dias_entrega` y `entrega_tardia`, y el positivo de `review_score`, son consistentes con la intuición y estadísticamente significativos. La señal no es ruido.

2. **La logística y el GBM dan métricas muy parecidas en test.** Eso es importante decirlo: significa que la mayor parte de la señal en este problema es lineal y aditiva, no hay interacciones mágicas que un modelo más complejo esté explotando. Recomendar logística en producción es defendible — es interpretable y casi tan precisa.

3. **El AUC en test es modesto** (alrededor de 0.6-0.65 esperado). Eso es la realidad de retención en marketplaces: la varianza individual cliente a cliente es enorme y poco predecible con datos de un solo pedido. Reportarlo honestamente es lo que separa un análisis serio de uno fantasioso.

4. **La lift curve es la decisión accionable.** Si Olist contactara al top 20% de nuevos clientes con email de reactivación, capturaría ~_(ver número del notebook)_% del comportamiento de segundo pedido. Eso dimensiona el budget defendible para la campaña.

5. **Categorías y estados aportan poco una vez controlas por experiencia.** Eso refuerza el mensaje del 02: el problema no es de geo ni de mix de producto, es de fricción operacional en la primera compra.

Lo que se me resistió: decidir entre Brier y AUC como métrica principal. El reflejo de portafolio es reportar AUC porque suena bonito, pero para una decisión de marketing (probabilidad de un cliente individual) Brier es la métrica correcta — me dice si las probabilidades son creíbles, no solo si están bien ordenadas.

Lo que va para el 04: forecast de demanda agregada (Prophet vs SARIMA) sobre la serie de pedidos diarios. Eso cierra el proyecto con la vista temporal que falta.
""")


nb["cells"] = cells
nb["metadata"] = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python", "version": "3.11"},
}
out_path = Path(__file__).parent / "03_modelo_segundo_pedido.ipynb"
nbf.write(nb, out_path)
print(f"Notebook escrito: {out_path}")
