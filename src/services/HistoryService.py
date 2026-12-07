from sqlalchemy.orm import Session

from src.payloads.schemas.SpeakingAssessmentSchema import SpeakingAssessmentResponse
from src.payloads.schemas.WritingAssessmentSchema import WritingAssessmentResponse
from src.repositories.HistoryRepository import HistoryRepository


class HistoryService:
    @staticmethod
    def _extract_cefr_code(cefr_text: str) -> str:
        upper = cefr_text.strip().upper()
        for code in ("C2", "C1", "B2", "B1", "A2", "A1"):
            if upper.startswith(code):
                return code
        return "B1"

    @classmethod
    def _resolve_cefr_id(cls, db: Session, cefr_text: str) -> int:
        code = cls._extract_cefr_code(cefr_text)
        cefr = HistoryRepository.get_cefr_by_code(db, code)
        if not cefr:
            raise ValueError(
                f"Master CEFR '{code}' belum tersedia di tabel mtr_cefr_levels."
            )
        return cefr.id

    @classmethod
    def save_writing_history(
        cls,
        db: Session,
        essay_text: str,
        result: WritingAssessmentResponse,
    ) -> int:
        cefr_id = cls._resolve_cefr_id(db, result.scores.cefr_level)

        detail_data = {
            "essay_text": essay_text,
            "corrected_text": result.corrected_text,
            "word_count": result.word_count,
            "character_count": result.character_count,
            "cohesion_score": result.scores.cohesion,
            "syntax_score": result.scores.syntax,
            "vocabulary_score": result.scores.vocabulary,
            "phraseology_score": result.scores.phraseology,
            "grammar_score": result.scores.grammar,
            "conventions_score": result.scores.conventions,
        }
        feedback_items = [
            {
                "error_type": fb.error_type,
                "original_phrase": fb.original_phrase,
                "suggested_phrase": fb.suggested_phrase,
                "explanation": fb.explanation,
            }
            for fb in result.feedback
        ]

        session = HistoryRepository.create_writing_session(
            db=db,
            cefr_level_id=cefr_id,
            overall_score=result.scores.overall_score,
            detail_data=detail_data,
            feedback_items=feedback_items,
        )
        return session.id

    @classmethod
    def save_speaking_history(
        cls,
        db: Session,
        result: SpeakingAssessmentResponse,
    ) -> int:
        cefr_id = cls._resolve_cefr_id(db, result.scores.cefr_level)

        detail_data = {
            "transcription": result.transcription,
            "duration_seconds": result.duration_seconds,
            "words_per_minute": result.words_per_minute,
            "accuracy_score": result.scores.accuracy,
            "fluency_score": result.scores.fluency,
            "prosodic_score": result.scores.prosodic,
        }
        feedback_items = [
            {
                "error_type": "Fluency/Tempo",
                "original_phrase": "",
                "suggested_phrase": "",
                "explanation": tip,
            }
            for tip in result.feedback
        ]

        session = HistoryRepository.create_speaking_session(
            db=db,
            cefr_level_id=cefr_id,
            overall_score=result.scores.total,
            detail_data=detail_data,
            feedback_items=feedback_items,
        )
        return session.id

    @classmethod
    def get_history_list(
        cls,
        db: Session,
        assessment_type: str | None = None,
        limit: int = 20,
        offset: int = 0,
    ) -> list[dict]:
        sessions = HistoryRepository.find_sessions(
            db=db,
            assessment_type=assessment_type,
            limit=limit,
            offset=offset,
        )

        items = []
        for s in sessions:
            preview_text = ""
            if s.assessment_type == "WRITING" and s.writing_detail:
                preview_text = s.writing_detail.essay_text[:100]
            elif s.assessment_type == "SPEAKING" and s.speaking_detail:
                preview_text = s.speaking_detail.transcription[:100]

            items.append(
                {
                    "session_id": s.id,
                    "assessment_type": s.assessment_type,
                    "overall_score": s.overall_score,
                    "cefr_code": s.cefr_level.code if s.cefr_level else "-",
                    "cefr_label": s.cefr_level.label if s.cefr_level else "-",
                    "preview_text": preview_text,
                    "created_at": s.created_at.isoformat() if s.created_at else None,
                }
            )
        return items

    @classmethod
    def get_history_detail(cls, db: Session, session_id: int) -> dict | None:
        s = HistoryRepository.find_session_by_id(db=db, session_id=session_id)
        if not s:
            return None

        detail_data = {}
        if s.assessment_type == "WRITING" and s.writing_detail:
            w = s.writing_detail
            detail_data = {
                "essay_text": w.essay_text,
                "corrected_text": w.corrected_text,
                "word_count": w.word_count,
                "character_count": w.character_count,
                "cohesion": w.cohesion_score,
                "syntax": w.syntax_score,
                "vocabulary": w.vocabulary_score,
                "phraseology": w.phraseology_score,
                "grammar": w.grammar_score,
                "conventions": w.conventions_score,
            }
        elif s.assessment_type == "SPEAKING" and s.speaking_detail:
            sp = s.speaking_detail
            detail_data = {
                "transcription": sp.transcription,
                "duration_seconds": sp.duration_seconds,
                "words_per_minute": sp.words_per_minute,
                "accuracy": sp.accuracy_score,
                "fluency": sp.fluency_score,
                "prosodic": sp.prosodic_score,
            }

        return {
            "session_id": s.id,
            "assessment_type": s.assessment_type,
            "overall_score": s.overall_score,
            "cefr_code": s.cefr_level.code if s.cefr_level else "-",
            "cefr_label": s.cefr_level.label if s.cefr_level else "-",
            "created_at": s.created_at.isoformat() if s.created_at else None,
            "detail": detail_data,
            "feedback": [
                {
                    "error_type": fb.error_type,
                    "original_phrase": fb.original_phrase,
                    "suggested_phrase": fb.suggested_phrase,
                    "explanation": fb.explanation,
                }
                for fb in s.feedbacks
            ],
        }
