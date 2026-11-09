from fastapi import APIRouter, File, HTTPException, UploadFile, status

from src.payloads.responses.CommonResponse import payload_response
from src.services.SpeakingAssessmentService import SpeakingAssessmentService

router = APIRouter(tags=["Speaking Assessment"], prefix="/v1/speaking")

ALLOWED_AUDIO_EXTENSIONS = {".wav", ".mp3", ".m4a", ".aac", ".flac", ".ogg", ".webm"}


@router.post("/assess", status_code=status.HTTP_200_OK)
async def assess_speaking_audio(
    audio_file: UploadFile = File(
        ..., description="File rekaman suara siswa (.wav, .m4a, .mp3, dll.)"
    ),
):
    """Endpoint untuk mentranskripsi dan menilai kemampuan wicara bahasa Inggris.

    Menerima upload file audio, menjalankan Speech-to-Text via Whisper (Beam Search 5),
    dan menghitung skor 4 dimensi (Accuracy, Fluency, Prosodic, Total) serta WPM.
    """
    # 1. Validasi ekstensi file audio
    filename = audio_file.filename or ""
    extension = "." + filename.split(".")[-1].lower() if "." in filename else ""

    if extension not in ALLOWED_AUDIO_EXTENSIONS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Format file '{extension}' tidak didukung. Harap unggah audio: {', '.join(ALLOWED_AUDIO_EXTENSIONS)}",
        )

    # 2. Baca bytes audio
    try:
        audio_bytes = await audio_file.read()
        if len(audio_bytes) == 0:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="File audio kosong (0 bytes).",
            )

        # 3. Jalankan penilaian suara via Whisper Service
        result = SpeakingAssessmentService.assess_audio(audio_bytes)

        return payload_response(
            status_code=status.HTTP_200_OK,
            message="Speech assessment completed successfully.",
            data=result.model_dump(),
        )

    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Terjadi kesalahan saat memproses penilaian suara: {str(exc)}",
        ) from exc
