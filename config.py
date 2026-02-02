"""Configuration settings for the multi-agent system."""

import os
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# Base directories
BASE_DIR = Path(__file__).resolve().parent
CALLS_DIR = BASE_DIR / "calls"
REPORTS_DIR = BASE_DIR / "reports"

# Create directories if they don't exist
CALLS_DIR.mkdir(exist_ok=True)
REPORTS_DIR.mkdir(exist_ok=True)

# API Keys
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

# Agent Configuration
AGENT_CONFIG = {
    "audio_validator": {
        "min_duration_seconds": 5,  # Minimum audio duration to be considered valid
        "max_silence_percentage": 0.7,  # Maximum percentage of silence allowed
        "min_speech_quality": 0.4,  # Minimum speech quality score (0-1)
    },
    "transcriber": {
        "model": "whisper",  # Options: "whisper", "google"
        "language": "en",  # Default language
        "whisper_model_size": "base",  # Options: "tiny", "base", "small", "medium", "large"
    },
    "emotion_analyzer": {
        "model": "openai",  # Options: "openai", "huggingface"
        "emotions": ["anger", "joy", "sadness", "fear", "surprise", "neutral"],
    },
    "strategy_generator": {
        "model": "openai",  # Options: "openai", "cohere"
        "temperature": 0.7,
        "max_tokens": 500,
    },
    "final_validator": {
        "confidence_threshold": 0.7,  # Minimum confidence score for validation
        "max_retries": 2,  # Maximum number of retry attempts
    },
}

# LLM Configuration
LLM_CONFIG = {
    "openai": {
        "model": "gpt-4",
        "temperature": 0.7,
    },
    "cohere": {
        "model": "command",
        "temperature": 0.7,
    },
}

# Logging Configuration
LOG_LEVEL = "INFO"
LOG_FILE = BASE_DIR / "agent_system.log"

# API Configuration (Optional)
API_HOST = "0.0.0.0"
API_PORT = 8000
API_WORKERS = 4