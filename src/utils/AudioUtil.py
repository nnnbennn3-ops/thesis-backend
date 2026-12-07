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
        """Memuat audio dari bytes ke numpy array float32 pada 16kHz mono."""
        print(
            f"[AudioUtil] Menerima {len(audio_bytes)} bytes | Header: {audio_bytes[:16]}"
        )

        try:
            audio_data, sr = sf.read(io.BytesIO(audio_bytes), dtype="float32")
        except Exception as sf_err:
            # Fallback 1: scipy.io.wavfile (toleran terhadap header WAV non-standar Android)
            try:
                from scipy.io import wavfile

                sr, raw_wav = wavfile.read(io.BytesIO(audio_bytes))
                if np.issubdtype(raw_wav.dtype, np.integer):
                    max_val = np.iinfo(raw_wav.dtype).max
                    audio_data = raw_wav.astype(np.float32) / float(max_val)
                else:
                    audio_data = raw_wav.astype(np.float32)
            except Exception:
                # Fallback 2: librosa
                try:
                    audio_data, sr = librosa.load(
                        io.BytesIO(audio_bytes),
                        sr=cls.TARGET_SAMPLE_RATE,
                        mono=True,
                    )
                    duration = float(len(audio_data) / cls.TARGET_SAMPLE_RATE)
                    return audio_data, duration
                except Exception as lib_err:
                    raise RuntimeError(
                        f"Gagal membaca audio ({sf_err} | {lib_err}). Header={audio_bytes[:16]!r}"
                    )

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
