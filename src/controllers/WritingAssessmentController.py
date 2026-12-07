from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from src.configs.database import get_db
from src.payloads.responses.CommonResponse import payload_response
from src.payloads.schemas.WritingAssessmentSchema import WritingAssessmentRequest
from src.services.HistoryService import HistoryService
from src.services.WritingAssessmentService import WritingAssessmentService

router = APIRouter(tags=["Writing Assessment"], prefix="/v1/writing")


@router.post("/assess", status_code=status.HTTP_200_OK)
def assess_writing_essay(
    request_data: WritingAssessmentRequest,
    db: Session = Depends(get_db),
):
    """Endpoint untuk menilai teks esai bahasa Inggris.

    - **text**: Teks esai minimal 10 karakter.
    - **generate_feedback**: Boolean (true/false) untuk mengaktifkan kartu saran tata bahasa.
    """
    try:
        result = WritingAssessmentService.assess_essay(request_data)
        HistoryService.save_writing_history(db, request_data.text, result)
        return payload_response(
            status_code=status.HTTP_200_OK,
            message="Essay assessment completed successfully.",
            data=result.model_dump(),
        )
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Terjadi kesalahan saat memproses penilaian esai: {str(exc)}",
        ) from exc
