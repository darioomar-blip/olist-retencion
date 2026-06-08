# Cómo subir este repo a GitHub

El repo local ya está listo. Branch `main`, 38 archivos, 1 commit, 2.6 MB. Falta el último paso, que tienes que hacer tú desde tu Mac porque requiere tu autenticación de GitHub.

## Opción A — Si tienes `gh` CLI (la rápida, ~30 segundos)

Abre Terminal y corre:

```bash
cd "/Users/dario/Downloads/Analisis de datos/olist-retencion"

# Crea el repo y sube en un solo comando
gh repo create darioomar-blip/olist-retencion \
  --public \
  --source=. \
  --description "Análisis de retención y segmentación del marketplace brasileño Olist (100k pedidos). Cohortes, RFM con K-Means, modelo logístico de segundo pedido, forecast Prophet vs SARIMA." \
  --push
```

Si no tienes `gh` instalado: `brew install gh && gh auth login` (toma 2 minutos).

## Opción B — Sin `gh` CLI (manual, ~2 minutos)

1. Entra a https://github.com/new
2. Repository name: `olist-retencion`
3. Owner: `darioomar-blip`
4. Public, NO inicialices con README/gitignore/license (ya están)
5. Clic en "Create repository"
6. Vuelve a Terminal:

```bash
cd "/Users/dario/Downloads/Analisis de datos/olist-retencion"
git remote add origin https://github.com/darioomar-blip/olist-retencion.git
git push -u origin main
```

(La primera vez te va a pedir usuario y un Personal Access Token — no la contraseña de GitHub. Si no tienes PAT: https://github.com/settings/tokens, "Generate new token (classic)" con scope `repo`.)

## Después del push

- Verifica que la URL `https://github.com/darioomar-blip/olist-retencion` carga bien y se ve el README con el banner.
- Edita el About del repo (icono de engranaje a la derecha): agrega tópicos `data-analysis`, `python`, `ecommerce`, `cohort-analysis`, `rfm`, `prophet`, `portfolio`. Esto ayuda a que aparezca en búsquedas y mejora SEO de tu perfil.
- Copia la URL para el primer comentario del post de LinkedIn.

## Para el post

El texto final del post y la imagen están en:
- `outputs/post_linkedin.md` — texto listo para copiar, con primer comentario incluido.
- `outputs/banner.png` — imagen 1200x1200 para adjuntar.

Recomendación de horario: martes/miércoles/jueves entre 8-10am o 5-7pm hora MX. El post tiene 1,580 caracteres (zona dulce) y la primera línea está pensada para ganarse el "ver más".

---

Cuando hagas el push, dime y cierro el último pendiente del log de proyectos (actualizar el campo Repo con el URL real en lugar del placeholder).
