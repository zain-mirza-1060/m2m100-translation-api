import time
import hashlib
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import RedirectResponse, JSONResponse
from pydantic import BaseModel, Field
from .model import translate, _get_device
from .config import MAX_REQUESTS_PER_MINUTE, CACHE_MAX_SIZE, SUPPORTED_LANGUAGES
from .utils import RateLimiter, TranslationCache, LongTextTranslator

app = FastAPI(
    title="Translation Service",
    description="Production-ready, low-latency translation microservice supporting 100+ languages with advanced caching, batching, and rate limiting.",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

rate_limiter = RateLimiter(MAX_REQUESTS_PER_MINUTE, 60)
cache = TranslationCache(CACHE_MAX_SIZE)
long_text_translator = LongTextTranslator(max_workers=4, target_tokens=100)

class TranslateRequest(BaseModel):
    text: str = Field(..., description="Text to translate", example="Hello, how are you?")
    source_lang: str = Field(default="en", description="Source language code", example="en")
    target_lang: str = Field(default="fr", description="Target language code", example="fr")
    use_async: bool = Field(default=False, description="Use async processing for better performance", example=False)
    max_workers: int = Field(default=4, description="Maximum number of parallel workers", example=4)

class BatchTranslateRequest(BaseModel):
    texts: list = Field(..., description="List of texts to translate", example=["Hello", "World", "How are you?"])
    source_lang: str = Field(default="en", description="Source language code", example="en")
    target_lang: str = Field(default="fr", description="Target language code", example="fr")

@app.middleware("http")
async def check_rate_limit(request: Request, call_next):
    if not rate_limiter.allow_request():
        return JSONResponse(
            status_code=429,
            content={"detail": "Too Many Requests", "error": "Rate limit exceeded"}
        )
    response = await call_next(request)
    return response

@app.post("/translate", 
          summary="Single Text Translation",
          description="Translate a single text from source language to target language with caching and performance metrics")
def translate_text(request: TranslateRequest):
    start_time = time.time()
    cache_key = hashlib.md5(f"{request.source_lang}:{request.target_lang}:{request.text}".encode()).hexdigest()
    
    cached_result = cache.get(cache_key)
    if cached_result:
        return {
            "translation": cached_result,
            "cached": True,
            "response_time_ms": round((time.time() - start_time) * 1000, 2)
        }
    
    try:
        if request.max_workers != 4:
            long_text_translator.parallel_translator.max_workers = request.max_workers
        
        result = long_text_translator.translate_long_text(
            text=request.text,
            source_lang=request.source_lang,
            target_lang=request.target_lang,
            translate_func=translate,
            use_async=request.use_async
        )
        
        cache.set(cache_key, result["translation"])
        return {
            "translation": result["translation"],
            "cached": False,
            "chunked": result.get("chunked", False),
            "chunks_processed": result.get("chunks_processed", 1),
            "response_time_ms": round((time.time() - start_time) * 1000, 2)
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/translate_batch",
          summary="Batch Text Translation", 
          description="Translate multiple texts efficiently with batch processing and cache-aware optimization")
def translate_text_batch(request: BatchTranslateRequest):
    start_time = time.time()
    results = []
    uncached_texts = []
    indices = []
    cached_count = 0
    
    for idx, text in enumerate(request.texts):
        cache_key = hashlib.md5(f"{request.source_lang}:{request.target_lang}:{text}".encode()).hexdigest()
        cached = cache.get(cache_key)
        
        if cached:
            results.append(cached)
            cached_count += 1
        else:
            results.append(None)
            uncached_texts.append(text)
            indices.append(idx)

    if uncached_texts:
        batch_results = long_text_translator.translate_long_text_batch(
            texts=uncached_texts,
            source_lang=request.source_lang,
            target_lang=request.target_lang,
            translate_func=translate,
            use_async=False
        )
        
        for i, batch_result in enumerate(batch_results):
            idx = indices[i]
            translation = batch_result["translation"]
            results[idx] = translation
            cache_key = hashlib.md5(f"{request.source_lang}:{request.target_lang}:{uncached_texts[i]}".encode()).hexdigest()
            cache.set(cache_key, translation)

    return {
        "translations": results,
        "cached_count": cached_count,
        "total_count": len(request.texts),
        "cache_hit_rate": f"{(cached_count / len(request.texts) * 100):.1f}%",
        "response_time_ms": round((time.time() - start_time) * 1000, 2)
    }

@app.get("/")
def root():
    return RedirectResponse(url="/docs")

@app.get("/languages",
         summary="Supported Languages",
         description="Get list of all supported language codes and names")
def get_supported_languages():
    return {
        "supported_languages": SUPPORTED_LANGUAGES,
        "total_languages": len(SUPPORTED_LANGUAGES),
        "total_combinations": len(SUPPORTED_LANGUAGES) * len(SUPPORTED_LANGUAGES)
    }

@app.get("/stats",
         summary="Cache Statistics",
         description="Get cache performance metrics and rate limiting information")
def get_cache_stats():
    return {
        "cache_stats": cache.get_stats(),
        "rate_limit": {
            "max_requests_per_minute": MAX_REQUESTS_PER_MINUTE
        }
    }

@app.get("/device",
         summary="Device Information",
         description="Get information about the current device (CPU/GPU) and system status")
def get_device_info():
    import torch
    device = _get_device()
    
    device_info = {
        "device": device,
        "cuda_available": torch.cuda.is_available(),
        "cuda_device_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
        "device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "memory_allocated": torch.cuda.memory_allocated(0) if torch.cuda.is_available() else 0,
        "memory_reserved": torch.cuda.memory_reserved(0) if torch.cuda.is_available() else 0
    }
    
    return device_info