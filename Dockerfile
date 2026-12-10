FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

RUN apt-get update \
    && apt-get install -y --no-install-recommends curl libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install CPU-only PyTorch first to keep the image small and fast on any Linux server
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu

COPY requirements.txt .
RUN pip install -r requirements.txt

# Download and cache the embedding model at BUILD time so runtime works 100% offline
ARG EMBEDDING_MODEL=intfloat/multilingual-e5-base
ENV HF_HOME=/opt/hf_cache
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('${EMBEDDING_MODEL}')"

ENV HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    EMBEDDING_MODEL=${EMBEDDING_MODEL}

# Verify the model loads strictly from local cache with offline flags enabled
RUN python -c "from sentence_transformers import SentenceTransformer; m = SentenceTransformer('${EMBEDDING_MODEL}'); print('Offline model verified, dim=', m.get_sentence_embedding_dimension())"

COPY . .

RUN mkdir -p /app/media /app/staticfiles

EXPOSE 8000
