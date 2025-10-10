# Local model paths for production deployment
MODEL_PATH = "/app/models/m2m100_418M"
TOKENIZER_PATH = "/app/models/m2m100_418M"
MAX_LENGTH = 1024
MAX_REQUESTS_PER_MINUTE = 60
CACHE_MAX_SIZE = 500

# Language codes supported by M2M100
SUPPORTED_LANGUAGES = {
    "en": "English", "fr": "French", "de": "German", "es": "Spanish", 
    "it": "Italian", "pt": "Portuguese", "ru": "Russian", "zh": "Chinese",
    "ja": "Japanese", "ko": "Korean", "ar": "Arabic", "hi": "Hindi",
    "th": "Thai", "vi": "Vietnamese", "tr": "Turkish", "pl": "Polish",
    "nl": "Dutch", "sv": "Swedish", "da": "Danish", "no": "Norwegian",
    "fi": "Finnish", "cs": "Czech", "hu": "Hungarian", "ro": "Romanian",
    "bg": "Bulgarian", "hr": "Croatian", "sk": "Slovak", "sl": "Slovenian",
    "et": "Estonian", "lv": "Latvian", "lt": "Lithuanian", "el": "Greek",
    "he": "Hebrew", "fa": "Persian", "ur": "Urdu", "bn": "Bengali",
    "ta": "Tamil", "te": "Telugu", "ml": "Malayalam", "kn": "Kannada",
    "gu": "Gujarati", "pa": "Punjabi", "or": "Odia", "as": "Assamese",
    "ne": "Nepali", "si": "Sinhala", "my": "Burmese", "km": "Khmer",
    "lo": "Lao", "ka": "Georgian", "am": "Amharic", "sw": "Swahili",
    "zu": "Zulu", "af": "Afrikaans", "sq": "Albanian", "az": "Azerbaijani",
    "be": "Belarusian", "bs": "Bosnian", "ca": "Catalan", "cy": "Welsh",
    "eu": "Basque", "gl": "Galician", "is": "Icelandic", "ga": "Irish",
    "mk": "Macedonian", "mt": "Maltese", "sr": "Serbian", "uk": "Ukrainian",
    "uz": "Uzbek", "kk": "Kazakh", "ky": "Kyrgyz", "tg": "Tajik",
    "mn": "Mongolian", "bo": "Tibetan", "dz": "Dzongkha",
    "id": "Indonesian", "ms": "Malay", "tl": "Filipino", "ceb": "Cebuano",
    "war": "Waray", "ilo": "Ilocano", "pam": "Kapampangan", "bcl": "Bikol",
    "hil": "Hiligaynon", "pag": "Pangasinan", "mrw": "Maranao", "tsg": "Tausug"
}
