import os
import torch
from pathlib import Path


class Settings:
    PROJECT_NAME: str = "Automated English Assesment API"
    VERSION: str = "1.0.0"
    API_V1_STR: str = "/api/v1"

    # Root Project
    BASE_DIR: Path = Path(__file__).resolve().parent.parent.parent

    # Weights Directory
    WEIGHTS_DIR: Path = BASE_DIR / "weights"
    ROBERTA_WEIGHTS_PATH: Path = WEIGHTS_DIR / "roberta_essay_scorer_best.pt"
    WHISPER_WEIGHTS_PATH: Path = WEIGHTS_DIR / "whisper_speech_scorer_sota.pt"

    DEVICE: str = "cuda" if torch.cuda.is_available() else "cpu"

    # Konfigurasi Model AI
    ROBERTA_MODEL_NAME: str = "roberta-base"
    ROBERTA_MAX_LENGTH: int = 512

    WHISPER_MODEL_NAME: str = "openai/whisper-base"
    WHISPER_BEAM_SIZE: int = 5

    # Target Aspek Penilaian
    WRITING_ASPECTS = [
        "cohesion",
        "syntax",
        "vocabulary",
        "phraseology",
        "grammar",
        "conventions",
    ]
    SPEAKING_ASPECTS = ["accuracy", "fluency", "prosodic", "total"]


settings = Settings()
