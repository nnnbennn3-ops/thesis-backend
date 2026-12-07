from sqlalchemy import Column, Float, Integer, String
from sqlalchemy.orm import relationship

from src.configs.database import Base


class CefrLevel(Base):
    __tablename__ = "mtr_cefr_levels"

    id = Column(Integer, primary_key=True, autoincrement=True)
    code = Column(String(10), unique=True, nullable=False, index=True)
    label = Column(String(100), nullable=False)
    min_writing_score = Column(Float, nullable=False, default=0.0)
    min_speaking_score = Column(Float, nullable=False, default=0.0)

    sessions = relationship("AssessmentSession", back_populates="cefr_level")
