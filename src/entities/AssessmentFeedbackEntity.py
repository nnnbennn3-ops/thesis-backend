from sqlalchemy import Column, ForeignKey, Integer, String, UnicodeText
from sqlalchemy.orm import relationship

from src.configs.database import Base


class AssessmentFeedback(Base):
    __tablename__ = "trx_assessment_feedbacks"

    id = Column(Integer, primary_key=True, autoincrement=True)
    session_id = Column(
        Integer,
        ForeignKey("trx_assessment_sessions.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    error_type = Column(String(100), nullable=False)
    original_phrase = Column(UnicodeText, nullable=False, default="")
    suggested_phrase = Column(UnicodeText, nullable=False, default="")
    explanation = Column(UnicodeText, nullable=False)

    session = relationship("AssessmentSession", back_populates="feedbacks")
