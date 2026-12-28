FROM python:3.10-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    TOKENIZERS_PARALLELISM=false

WORKDIR /app

COPY requirements.txt .
RUN pip install --upgrade pip && \
    pip install --index-url https://download.pytorch.org/whl/cpu torch && \
    pip install -r requirements.txt

COPY src/ ./src/
COPY scripts/ ./scripts/
COPY app/ ./app/
COPY trained_adapter/ ./trained_adapter/
COPY data/cultural_metaphors_sw.json ./data/cultural_metaphors_sw.json
COPY experiments/ ./experiments/
COPY paper/figures/ ./paper/figures/
COPY dvc.yaml README.md ./

ENV PYTHONPATH=/app/src

EXPOSE 8501

CMD ["streamlit", "run", "app/demo.py", "--server.port=8501", "--server.address=0.0.0.0"]
