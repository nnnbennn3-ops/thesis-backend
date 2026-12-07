import os
from urllib.parse import quote_plus
from dotenv import load_dotenv
import torch
from pathlib import Path

load_dotenv()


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

    # SQL Server
    DB_HOST: str = os.getenv("DB_HOST", "localhost")
    DB_PORT: str = os.getenv("DB_PORT", "1433")
    DB_NAME: str = os.getenv("DB_NAME", "db_english_assessment")
    DB_USER: str = os.getenv("DB_USER", "")
    DB_PASSWORD: str = os.getenv("DB_PASSWORD", "")
    DB_DRIVER: str = os.getenv("DB_DRIVER", "ODBC Driver 17 for SQL Server")

    @property
    def DATABASE_URL(self) -> str:
        if not self.DB_USER or not self.DB_PASSWORD:
            raise ValueError("DB_USER dan DB_PASSWORD wajib diisi di file .env!")
        driver_enc = quote_plus(self.DB_DRIVER)
        pass_enc = quote_plus(self.DB_PASSWORD)
        return (
            f"mssql+pyodbc://{self.DB_USER}:{pass_enc}"
            f"@{self.DB_HOST},{self.DB_PORT}/{self.DB_NAME}"
            f"?driver={driver_enc}&TrustServerCertificate=yes"
        )


settings = Settings()
