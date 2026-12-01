# Imagen de trabajo del proyecto: Python + JupyterLab + dependencias.
# El código NO se copia a la imagen: se monta como volumen (ver
# docker-compose.yml), así los cambios en el repo se ven sin reconstruir.
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONPATH=/app/src

RUN apt-get update \
    && apt-get install -y --no-install-recommends git \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt requirements-dev.txt ./
RUN pip install -r requirements.txt -r requirements-dev.txt

EXPOSE 8888

CMD ["sh", "-c", "jupyter lab --ip=0.0.0.0 --port=8888 --no-browser --allow-root --ServerApp.root_dir=/app --IdentityProvider.token=${JUPYTER_TOKEN:-turismorag}"]
