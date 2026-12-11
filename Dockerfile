# RAMD replication package: Python 3.9 + Java 17 (RA compliance checker).
FROM python:3.9-slim-bookworm

RUN apt-get update \
 && apt-get install -y --no-install-recommends openjdk-17-jre-headless \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /ramd

# CPU-only PyTorch first (keeps the image small), then the pinned requirements.
COPY requirements.txt pyproject.toml ./
RUN python -m pip install --no-cache-dir --no-deps torch==2.2.2 --index-url https://download.pytorch.org/whl/cpu \
 && python -m pip install --no-cache-dir -r requirements.txt \
 && python -m pip check

COPY . .
RUN pip install --no-cache-dir --no-deps -e .

# Embedding model in the image: non-LLM steps run offline.
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')"
ENV HF_HUB_OFFLINE=1 \
    TOKENIZERS_PARALLELISM=false \
    PYTHONWARNINGS=ignore

CMD ["./scripts/smoke_test.sh"]
