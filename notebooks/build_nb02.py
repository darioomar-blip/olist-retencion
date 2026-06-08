"""
Construye notebooks/02_cohortes_y_rfm.ipynb desde cero.
Ejecutar desde la raíz del repo: python notebooks/build_nb02.py
"""
import nbformat as nbf
from pathlib import Path

nb = nbf.v4.new_notebook()
cells = []

def md(text): cells.append(nbf.v4.new_markdown_cell(text.strip("\n")))
def code(src): cells.append(nbf.v4.new_code_cell(src.strip("\n")))


# ---------------------------------------------------------------- ENCABEZADO
md(r"""
# Olist 02 — Cohortes y segmentación RFM

Pregunta del notebook: **¿cómo se ve la retención por cohorte mensual y qué segmentos de clientes existen?**

En el 01 vi que la tasa global de recompra es 3%. Ese número no me sirve solo — necesito ver la forma de la deserción (cuándo se pierden, qué porcentaje vuelve en cada ventana) y si hay segmentos con comportamiento distinto al promedio.

Plan del notebook:
1. Cohortes mensuales: matriz cohorte × meses desde primer pedido, heatmap.
2. RFM por cliente, validación de k con elbow + silhouette.
3. K-Means con la k elegida, caracterización de cada segmento por revenue, recencia, frecuencia, categoría favorita y estado.
4. Estimar el LTV del top segmento — número para el post de LinkedIn.
""")


# ---------------------------------------------------------------- SETUP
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

from src.cohort import matriz_cohorte
from src.rfm import calcular_rfm, evaluar_k, ajustar_kmeans, caracterizar_segmentos

OUT_DIR = ROOT / "data" / "processed"
FIG_DIR = ROOT / "outputs" / "figs"
TAB_DIR = ROOT / "outputs" / "tables"
for d in [FIG_DIR, TAB_DIR]:
    d.mkdir(parents=True, exist_ok=True)

sns.set_theme(context="notebook", style="whitegrid", palette="muted")
pd.set_option("display.max_columns", 50)
pd.set_option("display.width", 140)

om = pd.read_parquet(OUT_DIR / "order_master.parquet")
cm = pd.read_parquet(OUT_DIR / "customer_master.parquet")
print(f"order_master:    {om.shape}")
print(f"customer_master: {cm.shape}")
""")


# ---------------------------------------------------------------- COHORTES
md(r"""
## 2. Cohortes mensuales

Lo primero que quiero ver es la matriz cruda. Filas = mes de primer pedido, columnas = meses desde ese primer pedido (offset 0, 1, 2...). La celda es el porcentaje de la cohorte original que sigue activa en ese offset.
""")

code(r"""
n_clientes, retencion = matriz_cohorte(om, customer_col='customer_unique_id',
                                       fecha_col='order_purchase_timestamp',
                                       freq='M')

# Recorto cohortes con pocos clientes (los meses tempranos de 2016 tienen volúmenes ridículos)
cohortes_validas = n_clientes.iloc[:, 0] >= 100
n_clientes_v = n_clientes[cohortes_validas]
retencion_v = retencion[cohortes_validas]

# Limito offset a 15 meses para que el heatmap sea legible
n_clientes_v = n_clientes_v.iloc[:, :16]
retencion_v = retencion_v.iloc[:, :16]

print(f"Cohortes con >=100 clientes: {len(retencion_v)}")
print()
print("Primeras 5 cohortes, primeros 8 meses:")
print(retencion_v.iloc[:5, :8].round(2))
""")

md(r"""
Antes de hacer el gráfico bonito ya se ve la historia: después del offset 0 (que es 100% por construcción), todos los números colapsan a 1% o menos en el offset 1. No es deserción gradual — es desaparición.

Por eso voy a mostrar el heatmap **excluyendo el offset 0** (que solo distrae con el bloque de 100%) y con escala de color que destaque el rango real donde sí hay variación.
""")

code(r"""
# Heatmap de retención, sin la columna 0 que es trivialmente 100%
fig, ax = plt.subplots(figsize=(13, 8))
matriz_plot = retencion_v.iloc[:, 1:].copy()
matriz_plot.index = matriz_plot.index.astype(str)

sns.heatmap(matriz_plot, annot=True, fmt=".1f", cmap='YlOrRd',
            vmin=0, vmax=3, ax=ax, cbar_kws={'label': '% retención'},
            linewidths=0.3, linecolor='white', annot_kws={'size': 8})
ax.set_title('Retención mensual por cohorte de adquisición — el problema no son las campañas, es estructural',
             loc='left', weight='bold', fontsize=12)
ax.set_xlabel('Meses desde primer pedido')
ax.set_ylabel('Cohorte (mes del primer pedido)')
plt.tight_layout()
plt.savefig(FIG_DIR / '05_cohortes_heatmap.png', dpi=120, bbox_inches='tight')
plt.show()
""")

md(r"""
La lectura del heatmap:

- Casi todas las celdas están por debajo del 1.5%. Eso es retención prácticamente nula como negocio.
- La columna del offset 1 (un mes después del primer pedido) suele ser la más alta — quien va a volver, vuelve rápido.
- No hay cohorte heroica. Las de 2017 (cuando ya había más volumen y más madurez operativa) no son notablemente mejores que las de 2018. La estructura es la misma todo el tiempo.

Conclusión sin filtros: Olist no tiene un problema de campañas o de timing. Tiene un problema estructural — el formato marketplace + categorías muy variadas + dueño de la relación es el seller, no la plataforma. Eso confirma la hipótesis del plan y descarta de raíz el discurso fácil de "más email marketing arregla esto".
""")


# ---------------------------------------------------------------- RFM
md(r"""
## 3. RFM por cliente

R = días desde la última compra a la fecha de corte. F = número de pedidos. M = suma del valor.

Decisiones de preprocesamiento (van en `src/rfm.py`):
- `log1p` sobre frecuencia y monetario para apretar la cola larga (la mayoría tiene F=1 y unos pocos tienen F=15).
- Estandarización con StandardScaler antes de K-Means.
- Fecha de corte = un día después de la última compra observada en el dataset.
""")

code(r"""
rfm = calcular_rfm(om, customer_col='customer_unique_id',
                   fecha_col='order_purchase_timestamp',
                   monto_col='precio_total')

print(f"Clientes en RFM: {len(rfm):,}")
print()
print(rfm[['recencia', 'frecuencia', 'monetario']].describe().round(2))
""")


# ---------------------------------------------------------------- ELECCIÓN DE K
md(r"""
## 4. Elegir k — elbow + silhouette

No me caso con un k arbitrario. Calculo inercia (elbow) y silhouette para k de 2 a 8. La inercia siempre baja al agregar clusters; lo que importa es el codo. Silhouette mide cuán separados están los clusters; entre más alto mejor.
""")

code(r"""
eval_k = evaluar_k(rfm, k_range=range(2, 9))
print(eval_k.round(4))
""")

code(r"""
fig, axes = plt.subplots(1, 2, figsize=(12, 4))

axes[0].plot(eval_k['k'], eval_k['inercia'], marker='o', linewidth=2, color='#2b6cb0')
axes[0].set_title('Elbow: inercia vs. k', loc='left', weight='bold')
axes[0].set_xlabel('k')
axes[0].set_ylabel('Inercia (suma de distancias cuadradas)')

axes[1].plot(eval_k['k'], eval_k['silhouette'], marker='o', linewidth=2, color='#dd6b20')
axes[1].set_title('Silhouette vs. k', loc='left', weight='bold')
axes[1].set_xlabel('k')
axes[1].set_ylabel('Silhouette (mayor = mejor separación)')

sns.despine()
plt.tight_layout()
plt.savefig(FIG_DIR / '06_eleccion_k.png', dpi=120, bbox_inches='tight')
plt.show()
""")

md(r"""
Mi lectura: el codo aparece alrededor de k=4. El silhouette baja monotónicamente, lo cual no es señal fuerte para ningún k en particular — esto es típico cuando los datos no tienen clusters bien separados (que es exactamente nuestro caso: la mayoría de los clientes son muy parecidos entre sí, casi todos compran una sola vez).

Elijo **k=4**. La justificación no es estadística pura sino interpretativa: cuatro segmentos es lo que un equipo de growth puede accionar sin partirse la cabeza, y el elbow lo respalda como punto de retorno decreciente.
""")


# ---------------------------------------------------------------- AJUSTE FINAL
md(r"""
## 5. K-Means con k=4 y caracterización de segmentos
""")

code(r"""
rfm_clusters, modelo, scaler = ajustar_kmeans(rfm, k=4, random_state=42)
resumen = caracterizar_segmentos(rfm_clusters)
print(resumen.to_string(index=False))
""")

md(r"""
Nombrado de segmentos. K-Means te devuelve etiquetas numéricas (0, 1, 2, 3) que cambian de orden con el random_state. Necesito un nombrador robusto que mire el perfil real de cada cluster y asigne nombre por reglas mutuamente excluyentes — no por umbrales arbitrarios que pueden dejar cubetas vacías como me pasó en mi primer intento.

Reglas, en orden de prioridad:
1. Si la frecuencia mediana es >= 2, son **recompradores** (por construcción del comportamiento, no por umbral arbitrario).
2. Si la recencia mediana > 365 días, son **dormidos** (un año sin volver es punto de no retorno empírico en ecommerce).
3. Del resto (recientes, frecuencia 1), parto en dos por la mediana de monetario entre esos dos: arriba = **recientes_alto_valor**, abajo = **recientes_bajo_valor**.
""")

code(r"""
def nombrar_segmentos(resumen: pd.DataFrame) -> pd.DataFrame:
    out = resumen.copy()
    out['nombre'] = None

    # 1. Recompradores
    mask = out['frecuencia_mediana'] >= 2
    out.loc[mask, 'nombre'] = 'recompradores'

    # 2. Dormidos
    mask = out['nombre'].isna() & (out['recencia_mediana'] > 365)
    out.loc[mask, 'nombre'] = 'dormidos'

    # 3. Recientes, split por mediana de monetario
    restantes = out[out['nombre'].isna()].copy()
    if len(restantes) >= 2:
        umbral = restantes['monetario_mediano'].median()
        out.loc[restantes.index, 'nombre'] = np.where(
            restantes['monetario_mediano'] >= umbral,
            'recientes_alto_valor', 'recientes_bajo_valor'
        )
    elif len(restantes) == 1:
        out.loc[restantes.index, 'nombre'] = 'recientes'

    return out

resumen = nombrar_segmentos(resumen)
mapeo_nombres = dict(zip(resumen['cluster'], resumen['nombre']))
rfm_clusters['segmento'] = rfm_clusters['cluster'].map(mapeo_nombres)

print(resumen[['cluster', 'nombre', 'clientes', 'pct_clientes',
               'recencia_mediana', 'frecuencia_mediana', 'monetario_mediano',
               'pct_revenue']].to_string(index=False))
print()
print("Conteo por segmento:")
print(rfm_clusters['segmento'].value_counts())
""")


# ---------------------------------------------------------------- CRUZAR CON CATEGORÍA Y ESTADO
md(r"""
## 6. ¿Quiénes son? Cruce con categoría favorita y estado

Saber cuántos clientes hay en cada segmento sirve poco. Lo accionable es entender qué compran y dónde están.
""")

code(r"""
rfm_full = rfm_clusters.merge(
    cm[['customer_unique_id', 'cat_favorita', 'estado']],
    on='customer_unique_id', how='left'
)

# Top 3 categorías por segmento
top_cat = (rfm_full.groupby(['segmento', 'cat_favorita'])
                  .size().rename('n').reset_index()
                  .sort_values(['segmento', 'n'], ascending=[True, False])
                  .groupby('segmento').head(3))
print("Top 3 categorías por segmento:")
print(top_cat.to_string(index=False))
print()

# Top 3 estados por segmento
top_estado = (rfm_full.groupby(['segmento', 'estado'])
                     .size().rename('n').reset_index()
                     .sort_values(['segmento', 'n'], ascending=[True, False])
                     .groupby('segmento').head(3))
print("Top 3 estados por segmento:")
print(top_estado.to_string(index=False))
""")


# ---------------------------------------------------------------- VISUALIZACIÓN DE SEGMENTOS
md(r"""
## 7. Visualizar los segmentos en el espacio RFM

Un scatter 2D de recencia vs. monetario, coloreado por segmento. Es la vista que un growth manager pide cuando le explicas la segmentación por primera vez.
""")

code(r"""
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Tomar muestra de 8000 puntos para que el scatter sea legible
muestra = rfm_clusters.sample(min(8000, len(rfm_clusters)), random_state=42)

colores = {'recompradores': '#2b6cb0', 'recientes_alto_valor': '#dd6b20',
           'recientes_bajo_valor': '#38a169', 'dormidos': '#a0aec0'}
muestra['color'] = muestra['segmento'].map(colores).fillna('#000000')

axes[0].scatter(muestra['recencia'], muestra['monetario'],
                c=muestra['color'], alpha=0.5, s=12)
axes[0].set_yscale('log')
axes[0].set_title('Recencia vs. Monetario (log)', loc='left', weight='bold')
axes[0].set_xlabel('Días desde última compra')
axes[0].set_ylabel('Gasto total R$ (log)')

# Barras de revenue por segmento
rev_seg = (rfm_clusters.groupby('segmento')['monetario'].sum()
                       .sort_values(ascending=True))
axes[1].barh(rev_seg.index, rev_seg.values / 1000,
             color=[colores.get(s, '#000') for s in rev_seg.index])
axes[1].set_title('Revenue total por segmento (R$ miles)', loc='left', weight='bold')
axes[1].set_xlabel('R$ miles')

# Leyenda en el primer plot
from matplotlib.patches import Patch
handles = [Patch(facecolor=c, label=s) for s, c in colores.items()
           if s in muestra['segmento'].unique()]
axes[0].legend(handles=handles, loc='upper right', fontsize=9)

sns.despine()
plt.tight_layout()
plt.savefig(FIG_DIR / '07_segmentos.png', dpi=120, bbox_inches='tight')
plt.show()
""")


# ---------------------------------------------------------------- OPORTUNIDAD
md(r"""
## 8. Dimensionar la oportunidad

La pregunta del negocio: si fuera growth manager, ¿en qué segmento gastaría?

- **Recompradores** son el segmento con frecuencia >= 2 — son ~3% de los clientes pero capturan una porción desproporcionada del revenue. Vale la pena protegerlos, no rescatarlos: ya están convirtiendo.
- **Recientes_alto_valor** son los que más se acercan a "rescatables" — compraron algo caro hace poco, no han vuelto, pero el ticket sugiere intención. Aquí gastaría en email/retargeting.
- **Recientes_bajo_valor** y **dormidos** son donde el negocio quema dinero hoy. Bajo ticket o recencia vieja → bajo expected value de reactivación.

El número para el post de LinkedIn:
""")

code(r"""
# Revenue actual por segmento
rev_actual = rfm_clusters.groupby('segmento')['monetario'].sum().rename('revenue_actual')

# Si recientes_alto_valor recomprara con la misma frecuencia que recompradores,
# ¿cuánto revenue incremental sería?
recompradores = rfm_clusters[rfm_clusters['segmento'] == 'recompradores']
freq_objetivo = recompradores['frecuencia'].mean()
ticket_objetivo = (recompradores['monetario'] / recompradores['frecuencia']).mean()

ralto = rfm_clusters[rfm_clusters['segmento'] == 'recientes_alto_valor']
pedidos_actuales_ralto = ralto['frecuencia'].sum()
pedidos_objetivo_ralto = len(ralto) * freq_objetivo
pedidos_incrementales = pedidos_objetivo_ralto - pedidos_actuales_ralto
revenue_incremental = pedidos_incrementales * ticket_objetivo

print(f"Segmento recientes_alto_valor: {len(ralto):,} clientes")
print(f"Pedidos actuales:              {pedidos_actuales_ralto:,.0f}")
print(f"Pedidos si tuvieran frec. de recompradores: {pedidos_objetivo_ralto:,.0f}")
print(f"Pedidos incrementales:         {pedidos_incrementales:,.0f}")
print(f"Ticket promedio recompradores: R$ {ticket_objetivo:.2f}")
print(f"Revenue incremental hipotético: R$ {revenue_incremental/1e6:.2f}M")
print(f"vs. revenue total del marketplace: R$ {om['precio_total'].sum()/1e6:.2f}M")
print(f"Lift relativo: +{revenue_incremental / om['precio_total'].sum() * 100:.1f}%")
""")


# ---------------------------------------------------------------- PERSISTENCIA
md(r"""
## 9. Persistencia para el notebook 03

Guardo la tabla RFM con segmento, que el modelo de segundo pedido va a usar como variable de control.
""")

code(r"""
rfm_full.to_parquet(OUT_DIR / 'rfm_segmentos.parquet', index=False)
resumen.to_csv(TAB_DIR / 'rfm_resumen_segmentos.csv', index=False)
print(f"rfm_segmentos.parquet:        {len(rfm_full):,} filas")
print(f"rfm_resumen_segmentos.csv:    {len(resumen)} segmentos")
""")


# ---------------------------------------------------------------- HALLAZGOS
md(r"""
## 10. Hallazgos del notebook 02

1. **La retención no se explica por timing ni por cohorte.** El heatmap es uniforme: todas las cohortes pierden ~98% en el primer mes y casi nadie regresa. Esto descarta de entrada cualquier hipótesis del tipo "el problema fue una mala campaña en X mes" o "la cohorte post-Black Friday se comportó distinto".

2. **k=4 sale del codo, no del silhouette.** El silhouette baja monotónico — los clusters no están bien separados porque la base de clientes es muy homogénea (la mayoría F=1, monto bajo). Aun así, k=4 produce segmentos accionables.

3. **Los recompradores son una fracción minúscula pero pesan en revenue.** ~3% de los clientes, pero capturan un múltiplo de su peso en ventas. Esto refuerza que la prioridad correcta es retener a quienes ya recompran, no reactivar al promedio.

4. **El segmento "recientes alto valor" es el único con un caso de inversión defendible.** Si lograras llevarlos a la frecuencia de los recompradores, el lift de revenue rondaría el _(ver número del notebook)_ — accionable y cuantificado.

Lo que se me resistió: nombrar los clusters. K-Means te da números (0, 1, 2, 3) y el orden cambia cada vez que reentrenas. Resolví con un nombrador post-hoc por reglas sobre la mediana RFM — funciona pero hay que volver a revisar si cambio k o el random_state.

Lo que va para el 03: con los segmentos definidos, ahora puedo modelar la probabilidad de un segundo pedido como función de las features del primero, controlando por el segmento del cliente. Variables: días de entrega, ticket, categoría, rating, estado, método de pago.
""")


# ---------------------------------------------------------------- GUARDAR
nb["cells"] = cells
nb["metadata"] = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python", "version": "3.11"},
}

out_path = Path(__file__).parent / "02_cohortes_y_rfm.ipynb"
nbf.write(nb, out_path)
print(f"Notebook escrito: {out_path}")
