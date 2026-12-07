from sqlalchemy import Column, Float, ForeignKey, Integer, UnicodeText
from sqlalchemy.orm import relationship

from src.configs.database import Base


class WritingDetail(Base):
    __tablename__ = "trx_writing_details"

    session_id = Column(
        Integer,
        ForeignKey("trx_assessment_sessions.id", ondelete="CASCADE"),
        primary_key=True,
    )
    essay_text = Column(UnicodeText, nullable=False)
    corrected_text = Column(UnicodeText, nullable=False, default="")
    word_count = Column(Integer, nullable=False)
    character_count = Column(Integer, nullable=False)
    cohesion_score = Column(Float, nullable=False)
    syntax_score = Column(Float, nullable=False)
    vocabulary_score = Column(Float, nullable=False)
    phraseology_score = Column(Float, nullable=False)
    grammar_score = Column(Float, nullable=False)
    conventions_score = Column(Float, nullable=False)

    session = relationship("AssessmentSession", back_populates="writing_detail")
