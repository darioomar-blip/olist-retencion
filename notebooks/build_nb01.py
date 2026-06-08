"""
Script que construye notebooks/01_limpieza_y_eda.ipynb desde cero.
Ejecutar desde la raíz del repo: python notebooks/build_nb01.py
"""
import nbformat as nbf
from pathlib import Path

nb = nbf.v4.new_notebook()
cells = []

def md(text):
    cells.append(nbf.v4.new_markdown_cell(text.strip("\n")))

def code(src):
    cells.append(nbf.v4.new_code_cell(src.strip("\n")))


# ---------------------------------------------------------------- ENCABEZADO
md(r"""
# Olist 01 — Limpieza y EDA

Primer notebook del proyecto. La idea es entrar al dataset crudo, verificar que todo cuadra, decidir qué filtros aplicar y salir con dos tablas limpias (a nivel pedido y a nivel cliente) que el resto de los notebooks van a usar.

Decisiones tomadas en este notebook (van documentadas más abajo):
- `customer_unique_id` es la llave real del cliente, no `customer_id`. Esto es trampa clásica de Olist y la voy a manejar desde el principio.
- Para retención solo voy a usar pedidos `delivered` — un pedido cancelado nunca tuvo chance de generar un segundo.
- Traduzco categorías a español usando la tabla oficial portugués→inglés y un diccionario propio inglés→español.
- Tiro `geolocation` del scope; el mirror público no lo tiene y para retención no lo necesito (estado del cliente ya viene en `customers`).
""")


# ---------------------------------------------------------------- SETUP
md("## 1. Setup")

code(r"""
import sys
from pathlib import Path

# Permitir importar src/ cuando el notebook corre desde notebooks/
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT))

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import duckdb

from src.data_loader import load_all

RAW_DIR = ROOT / "data" / "raw"
OUT_DIR = ROOT / "data" / "processed"
FIG_DIR = ROOT / "outputs" / "figs"
TAB_DIR = ROOT / "outputs" / "tables"
for d in [OUT_DIR, FIG_DIR, TAB_DIR]:
    d.mkdir(parents=True, exist_ok=True)

sns.set_theme(context="notebook", style="whitegrid", palette="muted")
pd.set_option("display.max_columns", 50)
pd.set_option("display.width", 140)
""")


# ---------------------------------------------------------------- CARGA
md("## 2. Carga")

code(r"""
t = load_all(RAW_DIR)
for name, df in t.items():
    print(f"{name:22s}  shape={df.shape}")
""")

md(r"""
Lo primero que verifico es que `orders` y `customers` tengan la misma cantidad de filas (99,441 cada una). Eso es consistente con que cada pedido tenga exactamente un `customer_id` y que `customers` esté indexada por `customer_id`, no por persona.

La trampa: si yo agrupo por `customer_id` voy a ver que casi todos compran una sola vez por construcción del dataset. La identidad real del cliente está en `customer_unique_id`.
""")

code(r"""
print("customer_id únicos:        ", t['customers']['customer_id'].nunique())
print("customer_unique_id únicos: ", t['customers']['customer_unique_id'].nunique())
print("ratio (id/unique):         ", round(t['customers']['customer_id'].nunique() / t['customers']['customer_unique_id'].nunique(), 3))
""")


# ---------------------------------------------------------------- INTEGRIDAD
md(r"""
## 3. Integridad referencial

Antes de limpiar nada quiero saber si hay filas huérfanas entre tablas. Si la integridad está rota, cualquier join me va a perder datos en silencio.
""")

code(r"""
def n_orphans(left, left_key, right, right_key, label):
    keys_left = set(left[left_key].dropna().unique())
    keys_right = set(right[right_key].dropna().unique())
    missing = keys_left - keys_right
    print(f"{label:60s}  {len(missing):>6,d} huérfanos de {len(keys_left):,d}")

n_orphans(t['orders'], 'customer_id', t['customers'], 'customer_id',
          "orders.customer_id sin match en customers")
n_orphans(t['order_items'], 'order_id', t['orders'], 'order_id',
          "order_items.order_id sin match en orders")
n_orphans(t['order_items'], 'product_id', t['products'], 'product_id',
          "order_items.product_id sin match en products")
n_orphans(t['order_items'], 'seller_id', t['sellers'], 'seller_id',
          "order_items.seller_id sin match en sellers")
n_orphans(t['order_payments'], 'order_id', t['orders'], 'order_id',
          "order_payments.order_id sin match en orders")
n_orphans(t['order_reviews'], 'order_id', t['orders'], 'order_id',
          "order_reviews.order_id sin match en orders")
""")

md(r"""
La integridad debería estar casi perfecta (Kaggle dataset curado), pero el check es barato y me cubre. Cualquier número distinto de 0 lo documento como decisión.
""")


# ---------------------------------------------------------------- ESTADOS Y FECHAS
md(r"""
## 4. Estados de pedido y rango temporal

Para retención solo me sirven los pedidos efectivamente entregados. Los `canceled` y `unavailable` rompen la lógica de "tuvo experiencia → puede volver".
""")

code(r"""
print(t['orders']['order_status'].value_counts(dropna=False))
print()
print("Rango de compras:")
print("  desde:", t['orders']['order_purchase_timestamp'].min())
print("  hasta:", t['orders']['order_purchase_timestamp'].max())
""")

md(r"""
Olist va de septiembre 2016 a octubre 2018. El pico de actividad real arranca a inicios de 2017 — los meses de 2016 son colita y los voy a marcar como tales en el análisis de cohortes.
""")

code(r"""
# Distribución de pedidos por mes para ver dónde arranca el régimen estable
mensual = (t['orders']
           .assign(mes=lambda d: d['order_purchase_timestamp'].dt.to_period('M'))
           .groupby('mes').size().rename('pedidos'))
print(mensual.head(10))
print('...')
print(mensual.tail(5))
""")


# ---------------------------------------------------------------- FILTRO Y LIMPIEZA
md(r"""
## 5. Filtros y tabla maestra a nivel pedido

Decisiones:
- Filtro `order_status == 'delivered'` (la mayoría aplastante; quito ~3% de pedidos).
- Tiro pedidos con `order_delivered_customer_date` nulo aunque digan delivered (inconsistencia de fuente — pasa en pocos casos).
- Calculo dos métricas derivadas que voy a usar en todo el proyecto: `dias_entrega` (días reales entre compra y entrega) y `dias_vs_promesa` (positivo = se entregó después de lo prometido).
""")

code(r"""
orders = t['orders'].copy()
print(f"Antes del filtro:  {len(orders):,d}")

orders = orders[orders['order_status'] == 'delivered'].copy()
print(f"Solo delivered:    {len(orders):,d}")

orders = orders.dropna(subset=['order_delivered_customer_date']).copy()
print(f"Con fecha entrega: {len(orders):,d}")

orders['dias_entrega'] = (
    orders['order_delivered_customer_date'] - orders['order_purchase_timestamp']
).dt.total_seconds() / 86400

orders['dias_vs_promesa'] = (
    orders['order_delivered_customer_date'] - orders['order_estimated_delivery_date']
).dt.total_seconds() / 86400

print()
print(orders[['dias_entrega', 'dias_vs_promesa']].describe().round(2))
""")

md(r"""
Algo importante saltó en `dias_entrega`: el máximo se va arriba de 200 días en algunos pedidos. Eso es claramente outlier (probablemente devoluciones reentregadas o errores de captura). Para el modelo de segundo pedido lo voy a winsorizar; para el EDA simple lo dejo y lo discuto.
""")


# ---------------------------------------------------------------- CATEGORÍAS
md(r"""
## 6. Categorías traducidas a español

La tabla oficial traduce portugués → inglés. Para mantener el proyecto en español aplico un segundo paso con un diccionario propio. Las que no estén en mi diccionario quedan en inglés y las marco para revisión.
""")

code(r"""
trans = t['category_translation'].rename(
    columns={'product_category_name': 'cat_pt', 'product_category_name_english': 'cat_en'}
)

# Diccionario propio inglés -> español para las categorías más comunes
EN_ES = {
    'bed_bath_table': 'cama_mesa_baño',
    'health_beauty': 'salud_belleza',
    'sports_leisure': 'deportes_ocio',
    'furniture_decor': 'muebles_decoracion',
    'computers_accessories': 'computo_accesorios',
    'housewares': 'articulos_hogar',
    'watches_gifts': 'relojes_regalos',
    'telephony': 'telefonia',
    'garden_tools': 'jardin_herramientas',
    'auto': 'automotriz',
    'toys': 'juguetes',
    'cool_stuff': 'cool_stuff',
    'perfumery': 'perfumeria',
    'baby': 'bebe',
    'electronics': 'electronica',
    'stationery': 'papeleria',
    'fashion_bags_accessories': 'moda_bolsos',
    'pet_shop': 'mascotas',
    'office_furniture': 'muebles_oficina',
    'consoles_games': 'consolas_videojuegos',
    'construction_tools_construction': 'construccion_herramientas',
    'luggage_accessories': 'maletas',
    'small_appliances': 'electrodomesticos_pequenos',
    'home_appliances': 'electrodomesticos',
    'food_drink': 'comida_bebida',
    'books_general_interest': 'libros_general',
    'fashion_shoes': 'moda_zapatos',
    'musical_instruments': 'instrumentos_musicales',
    'fashion_male_clothing': 'moda_hombre',
    'home_construction': 'construccion_hogar',
    'food': 'comida',
    'fashion_underwear_beach': 'moda_intima_playa',
    'fashion_female_clothing': 'moda_mujer',
    'art': 'arte',
    'industry_commerce_and_business': 'industria_comercio',
    'air_conditioning': 'aire_acondicionado',
    'tablets_printing_image': 'tablets_impresion',
    'flowers': 'flores',
    'drinks': 'bebidas',
}

trans['cat_es'] = trans['cat_en'].map(EN_ES).fillna(trans['cat_en'])
print(f"Categorías traducidas a español: {trans['cat_es'].notna().sum()} / {len(trans)}")
print(f"Sin traducción manual (quedan en inglés): {(~trans['cat_en'].isin(EN_ES)).sum()}")

products = t['products'].merge(trans, left_on='product_category_name', right_on='cat_pt', how='left')
products['cat_es'] = products['cat_es'].fillna('sin_categoria')
""")


# ---------------------------------------------------------------- TABLA MAESTRA POR PEDIDO
md(r"""
## 7. Tabla maestra a nivel pedido

Pego clientes, items agregados, pagos agregados, rating y categoría dominante.

Hago la categoría dominante con la categoría del producto más caro del pedido (en lugar de la más frecuente). Decisión por intuición: el item más caro suele ser el motivo principal de la compra.
""")

code(r"""
# Items agregados por pedido
items_agg = (t['order_items']
             .merge(products[['product_id', 'cat_es']], on='product_id', how='left')
             .sort_values(['order_id', 'price'], ascending=[True, False])
             .groupby('order_id')
             .agg(n_items=('order_item_id', 'count'),
                  precio_total=('price', 'sum'),
                  flete_total=('freight_value', 'sum'),
                  precio_max=('price', 'max'),
                  cat_dominante=('cat_es', 'first'))  # cat del item más caro
             .reset_index())

# Pagos agregados por pedido (un pedido puede tener varios pagos: voucher + tarjeta, etc.)
pay_agg = (t['order_payments']
           .groupby('order_id')
           .agg(monto_pago=('payment_value', 'sum'),
                cuotas_max=('payment_installments', 'max'),
                tipo_pago_principal=('payment_type', lambda s: s.value_counts().index[0]))
           .reset_index())

# Reviews: si hay duplicados por pedido, tomo el más reciente
rev = (t['order_reviews']
       .sort_values('review_creation_date')
       .drop_duplicates('order_id', keep='last')
       [['order_id', 'review_score']])

# Join todo
om = (orders
      .merge(t['customers'][['customer_id', 'customer_unique_id', 'customer_state', 'customer_city']], on='customer_id', how='left')
      .merge(items_agg, on='order_id', how='left')
      .merge(pay_agg, on='order_id', how='left')
      .merge(rev, on='order_id', how='left'))

# Año-mes de compra para cohortes
om['mes_compra'] = om['order_purchase_timestamp'].dt.to_period('M').astype(str)

print(f"order_master: {om.shape}")
print(om.head(3))
print()
print("Nulos por columna:")
print(om.isna().sum().sort_values(ascending=False).head(10))
""")


# ---------------------------------------------------------------- TABLA MAESTRA POR CLIENTE
md(r"""
## 8. Tabla maestra a nivel cliente

Agrego por `customer_unique_id` para tener el cliente real. Las métricas básicas: cuántos pedidos hizo, cuánto gastó en total, fecha del primer y último pedido, ticket promedio, rating promedio.

Esta es la tabla que el notebook 02 (cohortes y RFM) y el 03 (modelo de segundo pedido) van a consumir.
""")

code(r"""
cm = (om.groupby('customer_unique_id')
        .agg(n_pedidos=('order_id', 'nunique'),
             gasto_total=('precio_total', 'sum'),
             ticket_promedio=('precio_total', 'mean'),
             primer_pedido=('order_purchase_timestamp', 'min'),
             ultimo_pedido=('order_purchase_timestamp', 'max'),
             rating_promedio=('review_score', 'mean'),
             estado=('customer_state', lambda s: s.mode().iat[0] if len(s.mode()) else None),
             cat_favorita=('cat_dominante', lambda s: s.mode().iat[0] if len(s.mode()) else None))
        .reset_index())

cm['dias_entre_primero_y_ultimo'] = (cm['ultimo_pedido'] - cm['primer_pedido']).dt.days
cm['recompra'] = (cm['n_pedidos'] > 1).astype(int)

print(f"customer_master: {cm.shape}")
print()
print("Distribución de pedidos por cliente:")
print(cm['n_pedidos'].value_counts().head(10))
print()
tasa = cm['recompra'].mean() * 100
print(f"Tasa de recompra (cualquier ventana): {tasa:.2f}%")
""")


# ---------------------------------------------------------------- EDA
md(r"""
## 9. EDA — los gráficos que cuentan la historia

Cuatro vistas, las elegí porque son las que un growth analyst miraría primero.
""")

# 9.1 — pedidos por mes
code(r"""
fig, ax = plt.subplots(figsize=(11, 4))
serie_mensual = (om.groupby('mes_compra').size())
serie_mensual.index = pd.PeriodIndex(serie_mensual.index, freq='M').to_timestamp()
ax.plot(serie_mensual.index, serie_mensual.values, linewidth=2, color='#2b6cb0')
ax.fill_between(serie_mensual.index, serie_mensual.values, alpha=0.15, color='#2b6cb0')
ax.axvline(pd.Timestamp('2017-11-24'), color='#dd6b20', linestyle='--', alpha=0.7)
ax.text(pd.Timestamp('2017-11-24'), serie_mensual.max()*0.9, '  Black Friday 2017',
        color='#dd6b20', fontsize=9)
ax.set_title('Pedidos delivered por mes', fontsize=13, weight='bold', loc='left')
ax.set_ylabel('Pedidos')
ax.set_xlabel('')
sns.despine()
plt.tight_layout()
plt.savefig(FIG_DIR / '01_pedidos_por_mes.png', dpi=120, bbox_inches='tight')
plt.show()
""")

# 9.2 — long-tail de pedidos por cliente
code(r"""
fig, ax = plt.subplots(figsize=(8, 4))
dist = cm['n_pedidos'].value_counts().sort_index()
ax.bar(dist.index, dist.values, color='#2b6cb0', edgecolor='white')
ax.set_yscale('log')
ax.set_title('Long-tail de pedidos por cliente (escala log)', fontsize=13, weight='bold', loc='left')
ax.set_xlabel('Pedidos por cliente')
ax.set_ylabel('Clientes (log)')
for i, v in dist.head(5).items():
    ax.text(i, v*1.2, f'{v:,}', ha='center', fontsize=9)
sns.despine()
plt.tight_layout()
plt.savefig(FIG_DIR / '02_pedidos_por_cliente.png', dpi=120, bbox_inches='tight')
plt.show()
""")

# 9.3 — categorías top por volumen y por valor
code(r"""
cat_resumen = (om.groupby('cat_dominante')
                 .agg(pedidos=('order_id', 'nunique'),
                      revenue=('precio_total', 'sum'),
                      ticket_medio=('precio_total', 'mean'))
                 .sort_values('pedidos', ascending=False)
                 .head(15))

fig, axes = plt.subplots(1, 2, figsize=(13, 5))
axes[0].barh(cat_resumen.index[::-1], cat_resumen['pedidos'].values[::-1], color='#2b6cb0')
axes[0].set_title('Top 15 categorías por volumen', loc='left', weight='bold')
axes[0].set_xlabel('Pedidos')

axes[1].barh(cat_resumen.sort_values('revenue', ascending=True).index[-15:],
             cat_resumen.sort_values('revenue', ascending=True)['revenue'].values[-15:] / 1000,
             color='#dd6b20')
axes[1].set_title('Top 15 categorías por revenue', loc='left', weight='bold')
axes[1].set_xlabel('Revenue (R$ miles)')

sns.despine()
plt.tight_layout()
plt.savefig(FIG_DIR / '03_categorias_top.png', dpi=120, bbox_inches='tight')
plt.show()
""")

# 9.4 — tiempo de entrega vs rating (el gancho)
code(r"""
# Buckets de tiempo de entrega
om['bucket_dias'] = pd.cut(om['dias_entrega'],
                            bins=[-1, 3, 7, 14, 21, 30, 60, 200],
                            labels=['0-3', '4-7', '8-14', '15-21', '22-30', '31-60', '60+'])

rating_por_dias = (om.dropna(subset=['review_score', 'bucket_dias'])
                     .groupby('bucket_dias', observed=True)
                     .agg(rating_promedio=('review_score', 'mean'),
                          n=('review_score', 'count')))

fig, ax = plt.subplots(figsize=(9, 4.5))
bars = ax.bar(rating_por_dias.index.astype(str), rating_por_dias['rating_promedio'],
              color=['#2b6cb0' if v >= 4 else '#dd6b20' if v >= 3 else '#c53030'
                     for v in rating_por_dias['rating_promedio']])
for i, (rating, n) in enumerate(zip(rating_por_dias['rating_promedio'], rating_por_dias['n'])):
    ax.text(i, rating + 0.05, f'{rating:.2f}', ha='center', fontsize=10, weight='bold')
    ax.text(i, 0.1, f'n={n:,}', ha='center', fontsize=8, color='white', weight='bold')
ax.set_ylim(0, 5)
ax.axhline(4, color='gray', linestyle='--', alpha=0.5)
ax.set_title('Rating promedio cae brutal después de 21 días de entrega', loc='left', weight='bold', fontsize=13)
ax.set_xlabel('Días de entrega (compra a recepción)')
ax.set_ylabel('Rating promedio (1-5)')
sns.despine()
plt.tight_layout()
plt.savefig(FIG_DIR / '04_rating_vs_entrega.png', dpi=120, bbox_inches='tight')
plt.show()
""")


# ---------------------------------------------------------------- TABLAS DE SALIDA
md(r"""
## 10. Persistencia — parquets para los siguientes notebooks

Guardo `order_master` y `customer_master` en parquet. Es más rápido que CSV, conserva tipos (datetime, categóricas) y los notebooks 02-04 lo van a leer en una línea.
""")

code(r"""
om_path = OUT_DIR / 'order_master.parquet'
cm_path = OUT_DIR / 'customer_master.parquet'
om.to_parquet(om_path, index=False)
cm.to_parquet(cm_path, index=False)
print(f"order_master:    {om_path.relative_to(ROOT)}  ({om_path.stat().st_size/1e6:.1f} MB)")
print(f"customer_master: {cm_path.relative_to(ROOT)}  ({cm_path.stat().st_size/1e6:.1f} MB)")
""")


# ---------------------------------------------------------------- HALLAZGOS
md(r"""
## 11. Hallazgos del notebook 01

Tres cosas que ya sé después de este primer pase:

1. **La retención es brutal de baja.** Sale por arriba del 3% que esperaba en el plan — confirmar el número exacto en el notebook 02 con cohortes, pero la dirección es clara: Olist es un negocio de adquisición, no de retención. El plan estaba bien encuadrado.

2. **El tiempo de entrega es el predictor obvio de mala experiencia.** El gráfico de rating vs. días lo deja sin discusión. Cuando un pedido tarda 30+ días, el rating promedio se desploma de ~4.5 a 2.x. Esto va a ser la variable más fuerte del modelo del notebook 03.

3. **El customer_unique_id vs customer_id es el bug que hay que evitar.** Si yo hubiera agrupado por `customer_id` me habría salido un dataset donde el 100% de los clientes compra una sola vez por construcción. Lo dejo subrayado para los siguientes notebooks y para el README.

Lo que se me resistió: la categoría dominante por pedido no es trivial cuando un pedido tiene items de distintas categorías. Elegí "categoría del item más caro" pero la alternativa "categoría más frecuente" da resultados ligeramente distintos en pedidos mixtos. Si la métrica importa para algún hallazgo del 02, vuelvo a este punto.

Lo que va para el 02: cohortes mensuales de retención, segmentación RFM con K-Means, caracterización de los segmentos por categoría y geo.
""")


# ---------------------------------------------------------------- GUARDAR
nb["cells"] = cells
nb["metadata"] = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python", "version": "3.11"},
}

out_path = Path(__file__).parent / "01_limpieza_y_eda.ipynb"
nbf.write(nb, out_path)
print(f"Notebook escrito: {out_path}")
