"""
Genera outputs/banner.png — imagen principal del post de LinkedIn.
1200x1200, cuadrada (rinde mejor en mobile).
"""
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).parent.parent
om = pd.read_parquet(ROOT / "data/processed/order_master.parquet")
cm = pd.read_parquet(ROOT / "data/processed/customer_master.parquet")

# Distribución de pedidos por cliente
dist = cm["n_pedidos"].value_counts().sort_index().head(6)

fig = plt.figure(figsize=(12, 12), facecolor="white")
gs = GridSpec(3, 1, height_ratios=[1.1, 1.6, 1], hspace=0.35)

# ----- BLOQUE 1: HEADLINE
ax0 = fig.add_subplot(gs[0])
ax0.axis("off")
ax0.text(0.5, 0.85, "O L I S T", ha="center", va="top",
         fontsize=24, color="#2b6cb0", weight="bold")
ax0.text(0.5, 0.55, "97%", ha="center", va="center",
         fontsize=140, color="#1a202c", weight="black")
ax0.text(0.5, 0.13, "de sus clientes compran una sola vez",
         ha="center", va="center", fontsize=18, color="#1a202c")

# ----- BLOQUE 2: GRÁFICO
ax1 = fig.add_subplot(gs[1])
bars = ax1.bar(dist.index, dist.values, color=["#1a202c" if i == 1 else "#cbd5e0" for i in dist.index],
               edgecolor="white", linewidth=2)
ax1.set_yscale("log")
ax1.set_ylim(1, dist.values[0] * 1.5)
for i, v in zip(dist.index, dist.values):
    color = "white" if i == 1 else "#1a202c"
    ax1.text(i, v * 0.5 if i == 1 else v * 1.3, f"{v:,}",
             ha="center", fontsize=14, weight="bold",
             color=color, va="top" if i == 1 else "bottom")
ax1.set_xlabel("Pedidos por cliente", fontsize=13)
ax1.set_ylabel("Número de clientes (escala log)", fontsize=12)
ax1.set_xticks(dist.index)
ax1.spines["top"].set_visible(False)
ax1.spines["right"].set_visible(False)
ax1.grid(axis="y", alpha=0.3)
ax1.set_title("Distribución real de la base de clientes",
              loc="left", fontsize=14, weight="bold", pad=12)

# ----- BLOQUE 3: TAKEAWAY
ax2 = fig.add_subplot(gs[2])
ax2.axis("off")
takeaway = ("La narrativa fácil es \"falta más email marketing\".\n"
            "El dato dice otra cosa: 100k pedidos, 93k clientes,\n"
            "modelo de recompra con AUC 0.58.\n"
            "La retención no se rescata con campañas — es estructural.")
ax2.text(0.5, 0.75, takeaway, ha="center", va="top",
         fontsize=14, color="#2d3748", linespacing=1.6)

ax2.text(0.5, 0.05, "Dario Omar  ·  Análisis de Olist (2016-2018)  ·  Python · scikit-learn · Prophet",
         ha="center", va="bottom", fontsize=10, color="#718096", style="italic")

out_path = ROOT / "outputs" / "banner.png"
plt.savefig(out_path, dpi=120, bbox_inches="tight", facecolor="white")
print(f"Banner: {out_path}  ({out_path.stat().st_size/1024:.0f} KB)")
