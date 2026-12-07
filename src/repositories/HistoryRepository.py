from sqlalchemy.orm import Session, joinedload

from src.entities import (
    AssessmentFeedback,
    AssessmentSession,
    CefrLevel,
    SpeakingDetail,
    WritingDetail,
)


class HistoryRepository:
    @staticmethod
    def get_cefr_by_code(db: Session, code: str) -> CefrLevel | None:
        return db.query(CefrLevel).filter(CefrLevel.code == code).first()

    @staticmethod
    def create_writing_session(
        db: Session,
        cefr_level_id: int,
        overall_score: float,
        detail_data: dict,
        feedback_items: list[dict],
    ) -> AssessmentSession:
        session = AssessmentSession(
            assessment_type="WRITING",
            cefr_level_id=cefr_level_id,
            overall_score=overall_score,
        )
        db.add(session)
        db.flush()

        db.add(WritingDetail(session_id=session.id, **detail_data))
        for fb in feedback_items:
            db.add(AssessmentFeedback(session_id=session.id, **fb))

        db.commit()
        db.refresh(session)
        return session

    @staticmethod
    def create_speaking_session(
        db: Session,
        cefr_level_id: int,
        overall_score: float,
        detail_data: dict,
        feedback_items: list[dict],
    ) -> AssessmentSession:
        session = AssessmentSession(
            assessment_type="SPEAKING",
            cefr_level_id=cefr_level_id,
            overall_score=overall_score,
        )
        db.add(session)
        db.flush()

        db.add(SpeakingDetail(session_id=session.id, **detail_data))
        for fb in feedback_items:
            db.add(AssessmentFeedback(session_id=session.id, **fb))

        db.commit()
        db.refresh(session)
        return session

    @staticmethod
    def find_sessions(
        db: Session,
        assessment_type: str | None = None,
        limit: int = 20,
        offset: int = 0,
    ) -> list[AssessmentSession]:
        query = db.query(AssessmentSession).options(
            joinedload(AssessmentSession.cefr_level),
            joinedload(AssessmentSession.speaking_detail),
            joinedload(AssessmentSession.writing_detail),
        )
        if assessment_type:
            query = query.filter(
                AssessmentSession.assessment_type == assessment_type.upper()
            )
        return (
            query.order_by(AssessmentSession.created_at.desc())
            .offset(offset)
            .limit(limit)
            .all()
        )

    @staticmethod
    def find_session_by_id(db: Session, session_id: int) -> AssessmentSession | None:
        return (
            db.query(AssessmentSession)
            .options(
                joinedload(AssessmentSession.cefr_level),
                joinedload(AssessmentSession.speaking_detail),
                joinedload(AssessmentSession.writing_detail),
                joinedload(AssessmentSession.feedbacks),
            )
            .filter(AssessmentSession.id == session_id)
            .first()
        )
