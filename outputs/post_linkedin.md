# Post de LinkedIn — Olist

Formato: texto + 1 imagen (`outputs/banner.png`).
Target: ~1,600 caracteres.
Publicar martes/miércoles/jueves entre 8-10am o 5-7pm hora MX.

---

## Versión final

```
Analicé 100 mil pedidos de un marketplace y el dato que más me impactó es el más incómodo: el 97% de los clientes compran una sola vez.

Trabajé el dataset público de Olist (Brasil, 2016-2018) para responder algo concreto: si la retención es prácticamente nula, ¿vale la pena gastar en reactivar, o el problema es estructural?

Cómo lo hice:
- Datos: 8 tablas relacionales, 99k pedidos, 93k clientes únicos
- Stack: Python, pandas, scikit-learn, statsmodels, Prophet
- Técnicas: cohortes mensuales, RFM con K-Means, regresión logística con split temporal, forecast comparando Prophet vs SARIMA

Lo que encontré:

1. La retención es estructural, no táctica. El heatmap de cohortes es uniformemente plano — todas pierden ~98% al primer mes. No hay cohorte heroica, no hay efecto Black Friday rescatable.

2. Modelé probabilidad de segundo pedido a 180 días. AUC 0.58 en test (split temporal estricto, no aleatorio). La señal individual es débil y honesta. El gradient boosting no le ganó a la logística — la relación es lineal.

3. El predictor más fuerte fue el tiempo de entrega. El rating se desploma de 4.5 a 2.0 cuando la entrega pasa de 21 días. Categorías de consumo recurrente (cama-mesa-baño, salud-belleza) duplican las odds de volver.

Lo que me llevo: la trampa de portafolio en datasets así es contar la historia fácil ("hay que reactivar"). Decir que NO con un modelo calibrado detrás es más difícil y más valioso. Mi recomendación a un growth manager sería no gastar en email blast masivo; invertir en reducir tiempo de entrega y mejorar la primera experiencia. Los datos lo demuestran.

Si tuvieras este dataset, ¿qué pregunta harías que yo no hice?

#DataAnalytics #Python #Ecommerce #GrowthAnalytics #Portafolio #DataScience #MachineLearning
```

---

## Primer comentario (link al dashboard y al repo)

```
Dashboard interactivo (3 tabs: cohortes, segmentos con simulador de reactivación, forecast):
https://darioomar-olist.streamlit.app/

Repo completo con los 4 notebooks, módulos reusables y todas las figuras:
https://github.com/darioomar-blip/olist-retencion

Lo armé con la metodología que vengo aplicando a todos mis proyectos del portafolio: pregunta de negocio concreta, decisiones documentadas, español natural sin tono de IA.
```

---

## Notas de uso

- Caracteres del post principal: ~1,580 (dentro de la zona dulce 1,300-1,800).
- Primera línea: 132 caracteres → visible antes del "ver más" en mobile.
- Sin emojis decorativos (uno funcional si quieres agregar, no más).
- El link al GitHub va al PRIMER COMENTARIO, no en el cuerpo (LinkedIn penaliza links en el post).
- Imagen: `outputs/banner.png` — 1200x1200, cuadrada (mejor render en mobile).

## Variantes del hook si quieres A/B

1. **(usada)** "Analicé 100 mil pedidos de un marketplace y el dato que más me impactó es el más incómodo: el 97% de los clientes compran una sola vez."
2. "El 97% de los clientes de Olist compran una sola vez. La narrativa fácil es 'falta más email marketing'. Los datos dicen otra cosa."
3. "Pasé dos semanas modelando retención para un ecommerce y mi conclusión fue: no inviertan en reactivación. Lo demuestro abajo."

La 1 es la más directa, la 2 es más contraintuitiva, la 3 es la más arriesgada. Recomiendo la 1.
