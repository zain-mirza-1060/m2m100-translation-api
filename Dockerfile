FROM nvidia/cuda:11.8.0-cudnn8-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1

WORKDIR /app
ENV PYTHONPATH=/app

RUN apt-get update && apt-get install -y \
    python3.10 \
    python3.10-dev \
    python3-pip \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/* \
    && ln -s /usr/bin/python3.10 /usr/bin/python

RUN pip install --upgrade pip

COPY requirements-gpu.txt .
RUN pip install -r requirements-gpu.txt

COPY app/ ./app/
RUN mkdir -p ./models

RUN python -c "from transformers import AutoTokenizer, AutoModelForSeq2SeqLM; AutoTokenizer.from_pretrained('facebook/m2m100_418M').save_pretrained('/app/models/m2m100_418M'); AutoModelForSeq2SeqLM.from_pretrained('facebook/m2m100_418M').save_pretrained('/app/models/m2m100_418M')"

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]