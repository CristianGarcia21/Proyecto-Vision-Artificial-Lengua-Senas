FROM python:3.12-slim

# WITH_ML=true instala PyTorch (CPU), Ultralytics y Transformers para los adaptadores reales.
ARG WITH_ML=false

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# Ultralytics instala opencv-python, que necesita estas librerías del sistema.
RUN if [ "$WITH_ML" = "true" ]; then \
        apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
        && rm -rf /var/lib/apt/lists/*; \
    fi

COPY pyproject.toml ./
COPY src ./src

RUN if [ "$WITH_ML" = "true" ]; then \
        pip install --extra-index-url https://download.pytorch.org/whl/cpu ".[ml]"; \
    else \
        pip install .; \
    fi

RUN useradd --create-home appuser
USER appuser

EXPOSE 8000

HEALTHCHECK --interval=10s --timeout=3s --start-period=20s --retries=5 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/api/health')"

CMD ["uvicorn", "lsc_vision.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
