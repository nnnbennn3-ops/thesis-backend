import re
from difflib import SequenceMatcher
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import torch
from src.configs.config import settings
from src.payloads.schemas.WritingAssessmentSchema import WritingFeedbackItem


class FeedbackService:
    """Service penghasil umpan balik berbasis Transformer (T5 GEC) & Dynamic Diffing."""

    _model = None
    _tokenizer = None
    _is_loaded = False

    @classmethod
    def load_model(cls):
        """Memuat model T5 Grammar Correction secara lazy-loading."""
        if not cls._is_loaded:
            try:
                model_name = "vennify/t5-base-grammar-correction"
                print(f"[FeedbackService] Memuat model GEC '{model_name}'...")
                cls._tokenizer = AutoTokenizer.from_pretrained(model_name)
                cls._model = AutoModelForSeq2SeqLM.from_pretrained(model_name).to(
                    settings.DEVICE
                )
                cls._model.eval()
                cls._is_loaded = True
                print("[FeedbackService] Model T5 GEC siap digunakan!")
            except Exception as e:
                print(
                    f"[FeedbackService] Peringatan: Gagal memuat T5 GEC ({e}). Menggunakan fallback mode."
                )
                cls._is_loaded = False

    @classmethod
    def correct_sentence_ai(cls, sentence: str) -> str:
        """Mengoreksi kalimat menggunakan model T5."""
        if not cls._is_loaded:
            cls.load_model()

        if not cls._is_loaded or cls._model is None or cls._tokenizer is None:
            return sentence

        input_text = f"grammar: {sentence}"
        inputs = cls._tokenizer(
            input_text, max_length=128, truncation=True, return_tensors="pt"
        ).to(settings.DEVICE)

        with torch.no_grad():
            outputs = cls._model.generate(
                **inputs, max_length=128, num_beams=4, early_stopping=True
            )

        corrected = cls._tokenizer.decode(outputs[0], skip_special_tokens=True)
        return corrected.strip()

    @classmethod
    def generate_essay_feedback(cls, text: str) -> list[WritingFeedbackItem]:
        """Menganalisis teks esai secara dinamis dan menghasilkan kartu koreksi."""
        feedback_cards: list[WritingFeedbackItem] = []

        # 1. Pecah teks esai menjadi kalimat-kalimat
        sentences = re.split(r"(?<=[.!?])\s+", text.strip())

        for sentence in sentences:
            if len(sentence.strip()) < 5:
                continue

            # Koreksi kalimat secara dinamis via AI T5
            corrected_sentence = cls.correct_sentence_ai(sentence)

            # Jika kalimat sudah sempurna tanpa kesalahan, lewati
            if sentence.strip() == corrected_sentence.strip():
                continue

            # 2. Bandingkan perbedaan kata (SequenceMatcher diffing)
            orig_words = sentence.strip().split()
            corr_words = corrected_sentence.strip().split()

            matcher = SequenceMatcher(None, orig_words, corr_words)
            for tag, i1, i2, j1, j2 in matcher.get_opcodes():
                if tag in ("replace", "delete", "insert"):
                    original_phrase = " ".join(orig_words[i1:i2])
                    suggested_phrase = " ".join(corr_words[j1:j2])

                    # Hindari kartu kosong
                    if not original_phrase and not suggested_phrase:
                        continue

                    explanation = cls._generate_explanation(
                        tag, original_phrase, suggested_phrase
                    )
                    feedback_cards.append(
                        WritingFeedbackItem(
                            original_phrase=original_phrase
                            if original_phrase
                            else "[Missing word]",
                            suggested_phrase=suggested_phrase
                            if suggested_phrase
                            else "[Omit]",
                            explanation=explanation,
                            error_type="Grammar / Usage",
                        )
                    )

            if len(feedback_cards) >= 6:
                break

        return feedback_cards[:6]

    @staticmethod
    def _generate_explanation(tag: str, original: str, suggested: str) -> str:
        """Membuat narasi penjelasan edukatif secara otomatis berdasarkan tipe perubahan."""
        if tag == "replace":
            return f"Frasa '{original}' sebaiknya diubah menjadi '{suggested}' agar lebih tepat secara tata bahasa konteks."
        elif tag == "delete":
            return f"Kata '{original}' redundan atau tidak diperlukan dalam struktur kalimat ini."
        elif tag == "insert":
            return f"Perlu menambahkan kata '{suggested}' untuk melengkapi struktur kalimat."
        return "Perbaikan tata bahasa untuk kejelasan makna."
