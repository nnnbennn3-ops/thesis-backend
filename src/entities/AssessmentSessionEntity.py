from sqlalchemy import Column, DateTime, Float, ForeignKey, Integer, String, func
from sqlalchemy.orm import relationship

from src.configs.database import Base


class AssessmentSession(Base):
    __tablename__ = "trx_assessment_sessions"

    id = Column(Integer, primary_key=True, autoincrement=True)
    assessment_type = Column(String(20), nullable=False, index=True)
    cefr_level_id = Column(Integer, ForeignKey("mtr_cefr_levels.id"), nullable=False)
    overall_score = Column(Float, nullable=False)
    created_at = Column(DateTime, nullable=False, server_default=func.sysdatetime())

    cefr_level = relationship("CefrLevel", back_populates="sessions")
    speaking_detail = relationship(
        "SpeakingDetail",
        back_populates="session",
        uselist=False,
        cascade="all, delete-orphan",
    )
    writing_detail = relationship(
        "WritingDetail",
        back_populates="session",
        uselist=False,
        cascade="all, delete-orphan",
    )
    feedbacks = relationship(
        "AssessmentFeedback",
        back_populates="session",
        cascade="all, delete-orphan",
    )
