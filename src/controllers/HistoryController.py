from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy.orm import Session

from src.configs.database import get_db
from src.payloads.responses.CommonResponse import payload_response
from src.services.HistoryService import HistoryService

router = APIRouter(tags=["Assessment History"], prefix="/v1/history")


@router.get("", status_code=status.HTTP_200_OK)
def list_assessment_history(
    assessment_type: str | None = Query(
        default=None, description="Filter opsional: SPEAKING atau WRITING"
    ),
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    db: Session = Depends(get_db),
):
    """Mengambil daftar riwayat tes speaking & writing terbaru."""
    data = HistoryService.get_history_list(
        db=db,
        assessment_type=assessment_type,
        limit=limit,
        offset=offset,
    )
    return payload_response(
        status_code=status.HTTP_200_OK,
        message="Assessment History fetched successfully",
        data=data,
    )


@router.get("/{session_id}", status_code=status.HTTP_200_OK)
def get_assessment_history_detail(
    session_id: int,
    db: Session = Depends(get_db),
):
    """Mengambil detail lengkap satu sesi riwayat tes dan feedback-nya."""
    data = HistoryService.get_history_detail(db=db, session_id=session_id)
    if not data:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"History dengan session_id={session_id} tidak ditemukan.",
        )
    return payload_response(
        status_code=status.HTTP_200_OK,
        message="Assessment history detail fetched successfully.",
        data=data,
    )
