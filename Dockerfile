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

# Download and cache the embedding & extractive QA models at BUILD time so runtime works 100% offline
ARG EMBEDDING_MODEL=intfloat/multilingual-e5-base
ARG QA_MODEL=timpal0l/mdeberta-v3-base-squad2
ENV HF_HOME=/opt/hf_cache
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('${EMBEDDING_MODEL}')"
RUN python -c "from transformers import AutoTokenizer, AutoModelForQuestionAnswering; AutoTokenizer.from_pretrained('${QA_MODEL}'); AutoModelForQuestionAnswering.from_pretrained('${QA_MODEL}')"

ENV HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    EMBEDDING_MODEL=${EMBEDDING_MODEL} \
    QA_MODEL=${QA_MODEL}

# Verify both models load strictly from local cache with offline flags enabled
RUN python -c "from sentence_transformers import SentenceTransformer; m = SentenceTransformer('${EMBEDDING_MODEL}'); print('Offline model verified, dim=', m.get_sentence_embedding_dimension())" \
    && python -c "from transformers import AutoTokenizer, AutoModelForQuestionAnswering; AutoTokenizer.from_pretrained('${QA_MODEL}', local_files_only=True); AutoModelForQuestionAnswering.from_pretrained('${QA_MODEL}', local_files_only=True); print('Offline QA model verified')"

COPY . .

RUN mkdir -p /app/media /app/staticfiles

EXPOSE 8000
