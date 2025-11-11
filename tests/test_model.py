import pytest
from app.model import translate, translate_batch
from app.config import SUPPORTED_LANGUAGES

def test_translate_basic():
    result = translate("Hello", "en", "fr")
    assert isinstance(result, str)
    assert len(result) > 0

def test_translate_unsupported_language():
    result = translate("Hello", "xx", "fr")
    assert "Unsupported language pair" in result

def test_translate_empty_text():
    result = translate("", "en", "fr")
    assert isinstance(result, str)

def test_translate_long_text():
    long_text = "This is a very long text. " * 50
    result = translate(long_text, "en", "fr")
    assert isinstance(result, str)

def test_translate_batch():
    texts = ["Hello", "World", "How are you?"]
    results = translate_batch(texts, "en", "fr")
    assert len(results) == 3
    assert all(isinstance(r, str) for r in results)

def test_translate_batch_empty():
    results = translate_batch([], "en", "fr")
    assert results == []

def test_translate_batch_single():
    results = translate_batch(["Hello"], "en", "fr")
    assert len(results) == 1
    assert isinstance(results[0], str)

def test_multiple_language_pairs():
    test_cases = [
        ("en", "fr", "Hello"),
        ("fr", "de", "Bonjour"),
        ("de", "es", "Hallo"),
        ("es", "it", "Hola"),
        ("it", "pt", "Ciao")
    ]
    
    for source, target, text in test_cases:
        result = translate(text, source, target)
        assert isinstance(result, str)
        assert len(result) > 0

def test_supported_languages_coverage():
    common_languages = ["en", "fr", "de", "es", "it", "pt", "ru", "zh", "ja", "ko"]
    
    for lang in common_languages:
        assert lang in SUPPORTED_LANGUAGES
        result = translate("Hello", "en", lang)
        assert isinstance(result, str)

def test_translation_consistency():
    text = "Hello, how are you?"
    result1 = translate(text, "en", "fr")
    result2 = translate(text, "en", "fr")
    assert result1 == result2

def test_special_characters():
    special_texts = [
        "Hello, world!",
        "What's up?",
        "I'm fine, thank you.",
        "It's 3:30 PM.",
        "Email: test@example.com"
    ]
    
    for text in special_texts:
        result = translate(text, "en", "fr")
        assert isinstance(result, str)
        assert len(result) > 0

def test_numbers_and_punctuation():
    text = "The price is $19.99 (20% off)!"
    result = translate(text, "en", "fr")
    assert isinstance(result, str)
    assert len(result) > 0

def test_unicode_text():
    unicode_texts = [
        "Hello 世界",
        "مرحبا",
        "Привет",
        "こんにちは"
    ]
    
    for text in unicode_texts:
        result = translate(text, "en", "fr")
        assert isinstance(result, str)

def test_batch_consistency():
    texts = ["Hello", "World"]
    batch_results = translate_batch(texts, "en", "fr")
    individual_results = [translate(text, "en", "fr") for text in texts]
    
    assert batch_results == individual_results

def test_batch_large():
    texts = [f"Text {i}" for i in range(10)]
    results = translate_batch(texts, "en", "fr")
    assert len(results) == 10
    assert all(isinstance(r, str) for r in results)
