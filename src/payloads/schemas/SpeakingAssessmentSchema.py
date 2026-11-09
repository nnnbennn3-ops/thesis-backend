from pydantic import BaseModel


class SpeakingScoreDetail(BaseModel):
    """Skor 4 dimensi wicara (skala 0.0 - 10.0) dan estimasi CEFR."""

    accuracy: float
    fluency: float
    prosodic: float
    total: float
    cefr_level: str  # Ex: B1, C2, C1


class SpeakingAssessmentResponse(BaseModel):
    """Data response lengkap penilaian wicara."""

    transcription: str
    duration_seconds: float
    words_per_minute: float
    scores: SpeakingScoreDetail
    feedback: list[str] = []
