import pytest
import time
from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)

def test_health_check():
    response = client.get("/")
    assert response.status_code == 200
    assert response.json() == {"status": "API running"}

def test_supported_languages():
    response = client.get("/languages")
    assert response.status_code == 200
    data = response.json()
    assert "supported_languages" in data
    assert "total_languages" in data
    assert "total_combinations" in data
    assert data["total_languages"] > 100
    assert "en" in data["supported_languages"]
    assert "fr" in data["supported_languages"]

def test_cache_stats():
    response = client.get("/stats")
    assert response.status_code == 200
    data = response.json()
    assert "cache_stats" in data
    assert "rate_limit" in data
    assert "hits" in data["cache_stats"]
    assert "misses" in data["cache_stats"]
    assert "hit_rate" in data["cache_stats"]

def test_single_translation():
    payload = {
        "text": "Hello, how are you?",
        "source_lang": "en",
        "target_lang": "fr"
    }
    response = client.post("/translate", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert "translation" in data
    assert "cached" in data
    assert "response_time_ms" in data
    assert isinstance(data["cached"], bool)
    assert isinstance(data["response_time_ms"], (int, float))

def test_single_translation_cached():
    payload = {
        "text": "Hello, how are you?",
        "source_lang": "en",
        "target_lang": "fr"
    }
    response1 = client.post("/translate", json=payload)
    response2 = client.post("/translate", json=payload)
    
    assert response1.status_code == 200
    assert response2.status_code == 200
    
    data1 = response1.json()
    data2 = response2.json()
    
    assert data1["translation"] == data2["translation"]
    assert data1["cached"] == False
    assert data2["cached"] == True
    assert data2["response_time_ms"] < data1["response_time_ms"]

def test_batch_translation():
    payload = {
        "texts": ["Hello", "World", "How are you?"],
        "source_lang": "en",
        "target_lang": "fr"
    }
    response = client.post("/translate_batch", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert "translations" in data
    assert "cached_count" in data
    assert "total_count" in data
    assert "cache_hit_rate" in data
    assert "response_time_ms" in data
    assert len(data["translations"]) == 3
    assert data["total_count"] == 3

def test_batch_translation_cached():
    payload = {
        "texts": ["Hello", "World"],
        "source_lang": "en",
        "target_lang": "fr"
    }
    response1 = client.post("/translate_batch", json=payload)
    response2 = client.post("/translate_batch", json=payload)
    
    assert response1.status_code == 200
    assert response2.status_code == 200
    
    data1 = response1.json()
    data2 = response2.json()
    
    assert data1["translations"] == data2["translations"]
    assert data1["cached_count"] == 0
    assert data2["cached_count"] == 2
    assert data2["cache_hit_rate"] == "100.0%"

def test_unsupported_language():
    payload = {
        "text": "Hello",
        "source_lang": "xx",
        "target_lang": "fr"
    }
    response = client.post("/translate", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert "Unsupported language pair" in data["translation"]

def test_empty_text():
    payload = {
        "text": "",
        "source_lang": "en",
        "target_lang": "fr"
    }
    response = client.post("/translate", json=payload)
    assert response.status_code == 200

def test_long_text():
    long_text = "This is a very long text. " * 100
    payload = {
        "text": long_text,
        "source_lang": "en",
        "target_lang": "fr"
    }
    response = client.post("/translate", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert "translation" in data

def test_multiple_language_pairs():
    test_cases = [
        ("en", "fr", "Hello"),
        ("fr", "de", "Bonjour"),
        ("de", "es", "Hallo"),
        ("es", "it", "Hola"),
        ("it", "pt", "Ciao")
    ]
    
    for source, target, text in test_cases:
        payload = {
            "text": text,
            "source_lang": source,
            "target_lang": target
        }
        response = client.post("/translate", json=payload)
        assert response.status_code == 200
        data = response.json()
        assert "translation" in data

def test_batch_mixed_languages():
    payload = {
        "texts": ["Hello", "Bonjour", "Hola"],
        "source_lang": "en",
        "target_lang": "fr"
    }
    response = client.post("/translate_batch", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert len(data["translations"]) == 3

def test_response_time_consistency():
    payload = {
        "text": "Test response time",
        "source_lang": "en",
        "target_lang": "fr"
    }
    
    times = []
    for _ in range(5):
        response = client.post("/translate", json=payload)
        assert response.status_code == 200
        data = response.json()
        times.append(data["response_time_ms"])
    
    assert all(t > 0 for t in times)

def test_invalid_json():
    response = client.post("/translate", data="invalid json")
    assert response.status_code == 422

def test_missing_fields():
    payload = {"text": "Hello"}
    response = client.post("/translate", json=payload)
    assert response.status_code == 200

def test_extra_fields():
    payload = {
        "text": "Hello",
        "source_lang": "en",
        "target_lang": "fr",
        "extra_field": "ignored"
    }
    response = client.post("/translate", json=payload)
    assert response.status_code == 200

def test_batch_empty_list():
    payload = {
        "texts": [],
        "source_lang": "en",
        "target_lang": "fr"
    }
    response = client.post("/translate_batch", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["total_count"] == 0
    assert data["cached_count"] == 0

def test_batch_single_item():
    payload = {
        "texts": ["Hello"],
        "source_lang": "en",
        "target_lang": "fr"
    }
    response = client.post("/translate_batch", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert len(data["translations"]) == 1
    assert data["total_count"] == 1
