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
    def generate_essay_feedback(
        cls, text: str
    ) -> tuple[list[WritingFeedbackItem], str]:
        """Menganalisis teks esai secara dinamis, mengumpulkan kalimat terkoreksi & kartu koreksi."""
        feedback_cards: list[WritingFeedbackItem] = []
        corrected_sentences: list[str] = []

        sentences = re.split(r"(?<=[.!?])\s+", text.strip())

        for sentence in sentences:
            clean_sentence = sentence.strip()
            if len(clean_sentence) < 3:
                continue

            corrected_sentence = cls.correct_sentence_ai(clean_sentence)
            corrected_sentences.append(corrected_sentence)

            if clean_sentence == corrected_sentence:
                continue

            orig_words = clean_sentence.split()
            corr_words = corrected_sentence.split()

            matcher = SequenceMatcher(None, orig_words, corr_words)
            for tag, i1, i2, j1, j2 in matcher.get_opcodes():
                if tag in ("replace", "delete", "insert"):
                    original_phrase = "".join(orig_words[i1:i2])
                    suggested_phrase = "".join(corr_words[j1:j2])

                    if not original_phrase and not suggested_phrase:
                        continue

                    error_type, explanation = cls._generate_explanation(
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
                            error_type=error_type,
                        )
                    )

        full_corrected_text = " ".join(corrected_sentences)
        return feedback_cards[:10], full_corrected_text

    @staticmethod
    def _generate_explanation(
        tag: str, original: str, suggested: str
    ) -> tuple[str, str]:
        """Membuat narasi penjelasan edukatif cerdas berdasarkan tipe perbaikan kata."""
        orig_lower = original.lower().strip()
        sugg_lower = suggested.lower().strip()

        if tag == "insert":
            return (
                "Missing Word",
                f"Perlu menambahkan kata '{suggested}' agar struktur kalimat lengkap dan gramatikal.",
            )
        elif tag == "delete":
            return (
                "Redundancy",
                f"Kata '{original}' redundan atau tidak diperlukan dalam struktur kalimat ini.",
            )

        if sugg_lower == f"{orig_lower}s" or sugg_lower == f"{orig_lower}es":
            return (
                "Plural Noun",
                f"Kata benda '{original}' sebaiknya berbentuk jamak ('{suggested}') karena menyatakan kuantitas lebih dari satu.",
            )
        elif orig_lower == "for" and (
            sugg_lower == "to" or sugg_lower.startsWith("to ")
        ):
            return (
                "Infinitive Of Purpose",
                f"Gunakan bentuk to-infinitive ('{suggested}') untuk menyatakan tujuan aktivitas, bukan 'for'.",
            )
        elif (orig_lower.endswith("s") and not sugg_lower.endswith("s")) or (
            not orig_lower.endswith("s") and sugg_lower.endswith("s")
        ):
            return (
                "Subject-Verb Agreement",
                f"Bentuk kata kerja '{original}' perlu disesuaikan dengan subjek kalimat menjadi '{suggested}'.",
            )

        return (
            "Grammar / Word Choice",
            f"Frasa '{original}' sebaiknya diubah menjadi '{suggested}' agar lebih tepat dan natural sesuai konteks.",
        )
