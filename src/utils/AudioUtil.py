import io
import librosa
import numpy as np
import soundfile as sf
import torch
import whisper


class AudioUtil:
    TARGET_SAMPLE_RATE: int = 16000

    @classmethod
    def load_audio_from_bytes(cls, audio_bytes: bytes) -> tuple[np.ndarray, float]:
        """Memuat audio dari bytes ke numpy array float32 pada 16kHz mono.

        Returns:
            audio_array: numpy 1D array (16kHz mono)
            duration_seconds: panjang durasi rekaman dalam detik
        """
        try:
            audio_data, sr = sf.read(io.BytesIO(audio_bytes), dtype="float32")
        except Exception:
            audio_data, sr = librosa.load(
                io.BytesIO(audio_bytes),
                sr=cls.TARGET_SAMPLE_RATE,
                mono=True,
            )
            duration = float(len(audio_data) / cls.TARGET_SAMPLE_RATE)
            return audio_data, duration

        if len(audio_data.shape) > 1:
            audio_data = np.mean(audio_data, axis=1)

        if sr != cls.TARGET_SAMPLE_RATE:
            audio_data = librosa.resample(
                audio_data, orig_sr=sr, target_sr=cls.TARGET_SAMPLE_RATE
            )

        duration = float(len(audio_data) / cls.TARGET_SAMPLE_RATE)
        return audio_data.astype(np.float32), duration

    @staticmethod
    def calculate_wpm(word_count: int, duration_seconds: float) -> float:
        """Menghitung kecepatan bicara dalam Words Per Minute (WPM)."""
        if duration_seconds <= 0 or word_count == 0:
            return 0.0
        minutes = duration_seconds / 60.0
        return round(float(word_count / minutes), 1)

    @classmethod
    def compute_whisper_mel(
        cls,
        audio_array: np.ndarray,
        device: str = "cpu",
    ) -> torch.Tensor:
        """Menghasilkan 80-channel log-mel spectrogram resmi Whisper."""
        audio_padded = whisper.pad_or_trim(audio_array)
        mel = whisper.log_mel_spectrogram(audio_padded).unsqueeze(0).to(device)
        return mel.float()
