import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import whisper

from src.configs.config import settings
from src.payloads.schemas.SpeakingAssessmentSchema import (
    SpeakingAssessmentResponse,
    SpeakingScoreDetail,
)
from src.utils.AudioUtil import AudioUtil


class SelfAttentionPooling(nn.Module):
    """Mekanisme attention yang fokus mendengarkan suara aktif dan membuang hening."""

    def __init__(self, hidden_dim: int):
        super().__init__()
        self.attn = nn.Sequential(
            nn.Linear(hidden_dim, 128),
            nn.Tanh(),
            nn.Linear(128, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weights = F.softmax(self.attn(x), dim=1)  # [Batch, Time, 1]
        mean = torch.sum(x * weights, dim=1)
        std = torch.sqrt(
            torch.sum(weights * ((x - mean.unsqueeze(1)) ** 2), dim=1) + 1e-7
        )
        return torch.cat([mean, std], dim=-1)  # [Batch, hidden_dim * 2]


class UltimateSpeechEvaluator(nn.Module):
    """Arsitektur neural network evaluasi wicara Speechocean762 Ultimate."""

    def __init__(self, whisper_model: whisper.Whisper, num_outputs: int = 4):
        super().__init__()
        self.encoder = whisper_model.encoder
        hidden_dim = self.encoder.ln_post.normalized_shape[0]  # 768 pada whisper small

        self.pooler = SelfAttentionPooling(hidden_dim)
        self.norm = nn.LayerNorm(hidden_dim * 2)

        # Deep Regressor Head
        self.regressor = nn.Sequential(
            nn.Linear(hidden_dim * 2, 512),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(512, 128),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(128, num_outputs),
        )

    def forward(self, mel: torch.Tensor) -> torch.Tensor:
        features = self.encoder(mel)
        pooled = self.pooler(features)
        normed = self.norm(pooled)
        return self.regressor(normed)


class SpeakingAssessmentService:
    """Service untuk transkripsi dan penilaian wicara."""

    _whisper_model: whisper.Whisper | None = None
    _scorer_model: UltimateSpeechEvaluator | None = None
    _is_initialized: bool = False

    @classmethod
    def initialize(cls):
        """Memuat Whisper small model dan bobot speech scorer."""
        if cls._is_initialized:
            return

        print("[SpeakingService] Memuat Whisper small model...")
        cls._whisper_model = whisper.load_model("small", device=settings.DEVICE)

        print("[SpeakingService] Membangun arsitektur Ultimate Speech Evaluator ...")
        cls._scorer_model = UltimateSpeechEvaluator(
            whisper_model=cls._whisper_model,
            num_outputs=4,
        ).to(settings.DEVICE)

        # Load bobot hasil training Colab
        weights_path = str(settings.WHISPER_WEIGHTS_PATH)
        if os.path.exists(weights_path):
            print(f"[SpeakingService] Memuat bobot fine-tuned dari {weights_path} ...")
            state_dict = torch.load(weights_path, map_location=settings.DEVICE)
            cls._scorer_model.load_state_dict(state_dict)
            print(
                "[SpeakingService] Bobot Whisper Ultimate berhasil dimuat dengan baik!"
            )
        else:
            print(
                f"[SpeakingService] Bobot belum ditemukan di {weights_path}, menggunakan inisialisasi default."
            )

        cls._scorer_model.eval()
        cls._is_initialized = True

    @classmethod
    def _map_score_to_cefr(cls, total_score: float) -> str:
        """Memetakan skor wicara skala 0.0 - 10.0 ke level CEFR."""
        if total_score >= 8.5:
            return "C2 (Proficient / Mastery)"
        elif total_score >= 7.5:
            return "C1 (Effective Operational Proficiency)"
        elif total_score >= 6.0:
            return "B2 (Vantage / Upper Intermediate)"
        elif total_score >= 4.5:
            return "B1 (Threshold / Intermediate)"
        elif total_score >= 3.0:
            return "A2 (Waystage / Elementary)"
        return "A1 (Breakthrough / Beginner)"

    @classmethod
    def assess_audio(cls, audio_bytes: bytes) -> SpeakingAssessmentResponse:
        """Memproses rekaman audio: transkripsi + scoring 4 dimensi + WPM."""
        if not cls._is_initialized:
            cls.initialize()

        # Konversi audio ke 16kHz mono numpy array
        audio_array, duration_seconds = AudioUtil.load_audio_from_bytes(audio_bytes)

        # Transkripsi dengan Beam Search 5 (langsung via numpy array, 100% in-memory)
        trans_result = cls._whisper_model.transcribe(
            audio_array,
            beam_size=settings.WHISPER_BEAM_SIZE,
            initial_prompt="A student practicing English pronunciation reading sentences aloud.",
            language="en",
            temperature=0.0,
        )
        transcription = trans_result.get("text", "").strip()

        # Hitung WPM
        word_count = len(transcription.split())
        wpm = AudioUtil.calculate_wpm(word_count, duration_seconds)

        # Ekstraksi Mel-Spectrogram & Prediksi Skor 4 Dimensi
        mel = AudioUtil.compute_whisper_mel(audio_array, device=settings.DEVICE)
        with torch.no_grad():
            preds = cls._scorer_model(mel)
            raw_scores = preds.squeeze(0).cpu().numpy()

        # Speechocean 762
        accuracy = round(float(max(0.0, min(10.0, raw_scores[0]))), 2)
        fluency = round(float(max(0.0, min(10.0, raw_scores[1]))), 2)
        prosodic = round(float(max(0.0, min(10.0, raw_scores[2]))), 2)
        total = round(float(max(0.0, min(10.0, raw_scores[3]))), 2)

        cefr = cls._map_score_to_cefr(total)

        score_detail = SpeakingScoreDetail(
            accuracy=accuracy,
            fluency=fluency,
            prosodic=prosodic,
            total=total,
            cefr_level=cefr,
        )

        # Feedback kecepatan berbicara
        feedback_list: list[str] = []
        if wpm < 90 and wpm > 0:
            feedback_list.append(
                "Kecepatan bicara Anda cenderung lambat. Berlatihlah untuk mengurangi jeda panjang antar kata."
            )
        elif wpm > 165:
            feedback_list.append(
                "Kecepatan bicara Anda sangat cepat. Pastikan artikulasi dan penekanan kata tetap terdengar jelas."
            )
        elif wpm >= 100 and wpm <= 150:
            feedback_list.append(
                "Tempo dan ritme bicara Anda sangat natural dan ideal."
            )

        return SpeakingAssessmentResponse(
            transcription=transcription,
            duration_seconds=round(duration_seconds, 2),
            words_per_minute=wpm,
            scores=score_detail,
            feedback=feedback_list,
        )
