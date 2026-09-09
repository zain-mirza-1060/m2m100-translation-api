# Multilingual Translation Service

> A Dockerized FastAPI microservice serving M2M100 translation across ~100 languages, with caching, chunking and rate limiting.

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.104-009688?logo=fastapi&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![Transformers](https://img.shields.io/badge/Transformers-4.35-FFD21E?logo=huggingface&logoColor=black)
![Docker](https://img.shields.io/badge/Docker-2496ED?logo=docker&logoColor=white)
![CUDA](https://img.shields.io/badge/NVIDIA_CUDA-76B900?logo=nvidia&logoColor=white)
![pytest](https://img.shields.io/badge/pytest-0A9EDC?logo=pytest&logoColor=white)

## Overview

This project wraps Facebook's M2M100-418M multilingual neural machine translation model in a FastAPI service. It exposes single and batch translation endpoints, and it translates directly between language pairs without pivoting through English.

Around the model sit the pieces a real inference service needs: a thread-safe LRU cache, a sliding-window rate limiter, and a sentence- and paragraph-aware chunker that translates long inputs in parallel. The service runs on GPU or CPU. Docker images and a hardware-detecting build script make it straightforward to deploy offline with locally bundled model files.

## Features

**Translation API**
- **Single translation:** `POST /translate` translates text between language codes. It looks in the cache first and reports timing metrics, chunk counts and whether the result was cached.
- **Batch translation:** `POST /translate_batch` checks the cache per item, translates only the uncached texts, and returns the cache hit rate.
- **Language catalog:** `GET /languages` lists the supported language codes and names.

**Performance and resilience**
- **Thread-safe LRU cache:** An `OrderedDict`-based cache with locking and hit/miss statistics. The stats are exposed at `/stats`.
- **Sliding-window rate limiting:** HTTP middleware returns `429 Too Many Requests` once requests exceed the per-minute limit (60/min by default).
- **Long-text chunking:** Input is split by paragraph, sentence and word boundaries. Chunks are translated in parallel through a thread pool or an asyncio executor, selectable per request with `use_async` and `max_workers`.

**Hardware and deployment**
- **Automatic device selection:** The `DEVICE` variable or CUDA detection picks the device, with fp16 on GPU. `GET /device` reports device and memory status.
- **Offline model loading:** The M2M100 tokenizer files are bundled in the repo, and the model is loaded lazily from a local path.
- **Docker for GPU and CPU:** Separate Dockerfiles and compose files, plus `build.sh`, which detects NVIDIA Docker and builds the matching image.

**Quality**
- **Automated tests:** pytest suites cover the API, the model wrapper and the utilities.

## Architecture

The service is a single FastAPI application with in-process caching and model inference. Every request passes through rate-limiting middleware before it reaches a route handler. Handlers consult an in-memory LRU cache, and on a miss they hand the text to a chunking translator that drives the lazily loaded M2M100 model.

```mermaid
flowchart LR
    subgraph sg1["Client"]
        n_client["API Client"]
    end
    subgraph sg2["Backend"]
        n_api["FastAPI App"]
        n_limiter["Rate Limiter Middleware"]
        n_chunker["Chunker and Parallel Translator"]
        n_m2m["M2M100-418M Model"]
    end
    subgraph sg3["Data"]
        n_cache[/"LRU Translation Cache"/]
        n_modelfiles[("Local Model Files")]
    end
    subgraph sg4["Infrastructure"]
        n_docker["Docker GPU/CPU Runtime"]
    end
    n_client -->|HTTP request| n_limiter
    n_limiter -->|allowed request| n_api
    n_api -->|lookup/store| n_cache
    n_api -->|cache miss| n_chunker
    n_chunker -->|translate chunks| n_m2m
    n_m2m -->|lazy load weights| n_modelfiles
    n_docker -->|hosts| n_api
```

### How it works

1. A client sends an HTTP request, and the rate-limiter middleware either rejects it with `429` or lets it through.
2. The route handler computes an MD5 key from the language pair and text, then looks it up in the LRU cache.
3. On a cache hit, the stored translation is returned right away.
4. On a miss, the long-text translator splits the input into chunks and translates them in parallel, using a thread pool or an asyncio executor.
5. Each chunk runs through the M2M100 model and tokenizer, which are loaded lazily from local files. The model runs on GPU in fp16, or on CPU.
6. The result is stored in the cache and returned with timing and chunk metadata.

## Tech Stack

| Layer | Technology |
|-------|------------|
| Language | Python |
| Web framework | FastAPI, Uvicorn, Pydantic |
| ML | Hugging Face Transformers, PyTorch, SentencePiece, Accelerate |
| Model | Facebook M2M100-418M |
| Infrastructure | Docker, Docker Compose, NVIDIA CUDA |
| Testing | pytest, httpx |

## Project Structure

```
.
├── app/
│   ├── main.py            # FastAPI app, routes, rate-limit middleware
│   ├── model.py           # Model/tokenizer loading and device selection
│   ├── utils.py           # RateLimiter, TranslationCache, chunking/parallel translation
│   └── config.py          # Paths, limits, supported languages
├── models/
│   └── m2m100_418M/       # Tokenizer files (add model weights here)
├── tests/                 # test_api.py, test_model.py, test_utils.py
├── Dockerfile             # GPU image
├── Dockerfile.cpu         # CPU image
├── docker-compose.yml     # GPU deployment
├── docker-compose.cpu.yml # CPU deployment
├── build.sh               # Hardware-aware build/run script
├── requirements.txt
├── requirements-gpu.txt
└── .env.example
```

## Getting Started

### Prerequisites

- Python 3.10+, or Docker (with NVIDIA Docker for GPU)
- M2M100-418M model weights placed in `models/m2m100_418M/`. The repository includes only the tokenizer files.

### Installation

```bash
git clone https://github.com/zain-mirza-1060/m2m100-translation-api.git
cd m2m100-translation-api
pip install -r requirements.txt
```

### Environment Variables

| Variable | Description | Required |
|----------|-------------|----------|
| `DEVICE` | `auto` (default), `cpu`, or `cuda`/`gpu` to select the inference device | No |

The rate limit (60 requests/min) and cache size (500 entries) are set in `app/config.py`.

### Running locally

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

`app/config.py` sets the model path to `/app/models/m2m100_418M`, which matches the Docker layout. For a non-Docker run, either provide that path or edit `MODEL_PATH` and `TOKENIZER_PATH`.

With Docker:

```bash
./build.sh auto                                   # detect hardware, build and run
docker-compose up --build                         # GPU
docker-compose -f docker-compose.cpu.yml up --build   # CPU
```

Interactive docs are served at http://localhost:8000/docs, and ReDoc is at `/redoc`.

### Running tests

```bash
python -m pytest tests/
```

### Building / Deployment

```bash
./build.sh build-gpu   # build GPU image
./build.sh build-cpu   # build CPU image
./build.sh run-gpu     # start a built GPU image
./build.sh run-cpu     # start a built CPU image
```

## Usage

Translate a single text:

```bash
curl -X POST http://localhost:8000/translate \
  -H "Content-Type: application/json" \
  -d '{"text": "Hello, how are you?", "source_lang": "en", "target_lang": "fr"}'
```

Translate a batch:

```bash
curl -X POST http://localhost:8000/translate_batch \
  -H "Content-Type: application/json" \
  -d '{"texts": ["Hello", "World", "How are you?"], "source_lang": "en", "target_lang": "de"}'
```

The batch response includes `translations`, `cached_count`, `total_count` and `cache_hit_rate`.

Inspect the service:

```bash
curl http://localhost:8000/languages   # supported languages
curl http://localhost:8000/stats       # cache stats and rate limit
curl http://localhost:8000/device      # CPU/GPU status
```

## License

Released under the MIT License, see [LICENSE](LICENSE).
