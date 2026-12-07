from pydantic import BaseModel, Field


class WritingAssessmentRequest(BaseModel):
    """Schema input untuk penilaian esai."""

    text: str = Field(
        ...,
        min_length=10,
        description="Teks esai bahasa Inggris yang akan dinilai.",
        example="Technology has changed our life significantly in the modern era ...",
    )
    generate_feedback: bool = Field(
        default=True,
        description="Flag apakah ingin menghasilkan kartu saran koreksi tata bahasa.",
    )


class WritingScoreDetail(BaseModel):
    """Skor 6 dimensi berdasarkan dataset ELLIPSE (skala 1.0 - 5.0) can CEFR."""

    cohesion: float
    syntax: float
    vocabulary: float
    phraseology: float
    grammar: float
    conventions: float
    overall_score: float
    cefr_level: str  # Ex: B1, B2, C1


class WritingFeedbackItem(BaseModel):
    """Kartu umpan balik koreksi kata / frasa."""

    original_phrase: str
    suggested_phrase: str
    explanation: str
    error_type: str = "Grammar / Phrasing"


class WritingAssessmentResponse(BaseModel):
    """Data response lengkap penilaian esai."""

    word_count: int
    character_count: int
    scores: WritingScoreDetail
    feedback: list[WritingFeedbackItem] = []
    corrected_text: str = ""
