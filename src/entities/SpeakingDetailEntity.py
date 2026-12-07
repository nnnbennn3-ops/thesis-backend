from sqlalchemy import Column, Float, ForeignKey, Integer, UnicodeText
from sqlalchemy.orm import relationship

from src.configs.database import Base


class SpeakingDetail(Base):
    __tablename__ = "trx_speaking_details"

    session_id = Column(
        Integer,
        ForeignKey("trx_assessment_sessions.id", ondelete="CASCADE"),
        primary_key=True,
    )
    transcription = Column(UnicodeText, nullable=False)
    duration_seconds = Column(Float, nullable=False)
    words_per_minute = Column(Float, nullable=False)
    accuracy_score = Column(Float, nullable=False)
    fluency_score = Column(Float, nullable=False)
    prosodic_score = Column(Float, nullable=False)

    session = relationship("AssessmentSession", back_populates="speaking_detail")
