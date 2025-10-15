import os
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from .config import MODEL_PATH, TOKENIZER_PATH, MAX_LENGTH, SUPPORTED_LANGUAGES

tokenizer = None
model = None
device = None

def _get_device():
    global device
    if device is not None:
        return device
    
    device_env = os.getenv("DEVICE", "auto").lower()
    
    if device_env == "cpu":
        device = "cpu"
    elif device_env == "cuda" or device_env == "gpu":
        if torch.cuda.is_available():
            device = "cuda"
        else:
            device = "cpu"
    else:
        if torch.cuda.is_available():
            device = "cuda"
        else:
            device = "cpu"
    
    return device

def _load_models():
    global tokenizer, model
    
    if tokenizer is not None:
        return
    
    device = _get_device()
    
    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_PATH)
    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_PATH)
    
    if device == "cuda":
        model = model.to(device)
        if torch.cuda.is_available():
            model = model.half()

def translate(text: str, source_lang="en", target_lang="fr"):
    _load_models()
    
    if source_lang not in SUPPORTED_LANGUAGES or target_lang not in SUPPORTED_LANGUAGES:
        return f"Unsupported language pair: {source_lang} -> {target_lang}"
    
    try:
        device = _get_device()
        tokenizer.src_lang = source_lang
        inputs = tokenizer(text, return_tensors="pt", max_length=MAX_LENGTH, truncation=True)
        
        if device == "cuda":
            inputs = {k: v.to(device) for k, v in inputs.items()}
        
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                forced_bos_token_id=tokenizer.get_lang_id(target_lang),
                max_length=MAX_LENGTH,
                num_beams=4,
                early_stopping=True
            )
        
        translation = tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        if translation and len(translation.strip()) > 0:
            return translation
        else:
            return f"Translation failed for: {text}"
            
    except Exception as e:
        return f"Translation failed for: {text}"

def translate_batch(texts: list, source_lang="en", target_lang="fr"):
    _load_models()
    
    translations = []
    for text in texts:
        translations.append(translate(text, source_lang, target_lang))
    return translations
