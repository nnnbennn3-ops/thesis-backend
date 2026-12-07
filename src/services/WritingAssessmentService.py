import os
import torch
import torch.nn as nn
from transformers import AutoModel, AutoTokenizer

from src.configs.config import settings
from src.payloads.schemas.WritingAssessmentSchema import (
    WritingAssessmentRequest,
    WritingAssessmentResponse,
    WritingScoreDetail,
)
from src.services.FeedbackService import FeedbackService


class MeanPooling(nn.Module):
    """Mean Pooling layer dengan attention mask weighting."""

    def forward(
        self, last_hidden_state: torch.Tensor, attention_mask: torch.Tensor
    ) -> torch.Tensor:
        input_mask_expanded = (
            attention_mask.unsqueeze(-1).expand(last_hidden_state.size()).float()
        )
        sum_embeddings = torch.sum(last_hidden_state * input_mask_expanded, 1)
        sum_mask = input_mask_expanded.sum(1)
        sum_mask = torch.clamp(sum_mask, min=1e-9)
        return sum_embeddings / sum_mask


class RobertaEssayEvaluator(nn.Module):
    """Arsitektur neural network evaluasi esai sesuai training Colab."""

    def __init__(self, model_name: str = "roberta-base", num_targets: int = 4):
        super().__init__()
        self.roberta = AutoModel.from_pretrained(model_name)
        self.pooler = MeanPooling()

        hidden_size = self.roberta.config.hidden_size
        self.norm = nn.LayerNorm(hidden_size)

        self.regressor = nn.Sequential(
            nn.Linear(hidden_size, 256),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(256, num_targets),
        )

    def forward(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor
    ) -> torch.Tensor:
        outputs = self.roberta(input_ids=input_ids, attention_mask=attention_mask)
        pooled_features = self.pooler(outputs.last_hidden_state, attention_mask)
        normed_features = self.norm(pooled_features)
        return self.regressor(normed_features)


class WritingAssessmentService:
    """Service untuk menjalankan inference scoring esai."""

    _model: RobertaEssayEvaluator | None = None
    _tokenizer: AutoTokenizer | None = None
    _is_initialized: bool = False

    @classmethod
    def initialize(cls):
        """Inisialisasi tokenizer dan arsitektur model RoBERTa."""
        if cls._is_initialized:
            return

        print(
            f"[WritingService] Menginisialisasi tokenizer '{settings.ROBERTA_MODEL_NAME}'..."
        )
        cls._tokenizer = AutoTokenizer.from_pretrained(settings.ROBERTA_MODEL_NAME)

        print("[WritingService] Membangun arsitektur RoBERTa Essay Evaluator...")
        cls._model = RobertaEssayEvaluator(
            model_name=settings.ROBERTA_MODEL_NAME,
            num_targets=4,
        ).to(settings.DEVICE)

        # Load weights hasil training Colab
        weights_path = str(settings.ROBERTA_WEIGHTS_PATH)
        if os.path.exists(weights_path):
            print(f"[WritingService] Memuat bobot fine-tuned dari {weights_path}...")
            state_dict = torch.load(weights_path, map_location=settings.DEVICE)
            cls._model.load_state_dict(state_dict)
            print("[WritingService] Bobot RoBERTa berhasil dimuat 100%!")
        else:
            print(
                f"[WritingService] Bobot belum ditemukan di {weights_path}, menggunakan bobot dasar."
            )

        cls._model.eval()
        cls._is_initialized = True

    @classmethod
    def _map_score_to_cefr(cls, score: float) -> str:
        """Memetakan skor skala 1.0 - 5.0 ke standar level CEFR internasional."""
        if score >= 4.5:
            return "C2 (Proficient)"
        elif score >= 3.8:
            return "C1 (Advanced)"
        elif score >= 3.0:
            return "B2 (Vantage / Upper Intermediate)"
        elif score >= 2.2:
            return "B1 (Threshold / Intermediate)"
        elif score >= 1.5:
            return "A2 (Waystage / Elementary)"
        return "A1 (Breakthrough / Beginner)"

    @classmethod
    def assess_essay(
        cls, payload: WritingAssessmentRequest
    ) -> WritingAssessmentResponse:
        """Menilai teks esai dan menghasilkan skor per dimensi + feedback."""
        if not cls._is_initialized:
            cls.initialize()

        text = payload.text.strip()
        words = text.split()
        word_count = len(words)
        char_count = len(text)

        # Tokenisasi teks
        inputs = cls._tokenizer(
            text,
            max_length=settings.ROBERTA_MAX_LENGTH,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        ).to(settings.DEVICE)

        # Prediksi skor via Neural Network
        with torch.no_grad():
            preds = cls._model(inputs["input_ids"], inputs["attention_mask"])
            # Format target: [cohesion, syntax, vocabularuy, grammar] (Skala 1.0 - 5.0)
            raw_scores = preds.squeeze(0).cpu().numpy()

        # Clamp skor agar selalu ada dalam batas valid (1.0 - 5.0)
        cohesion = round(float(max(1.0, min(5.0, raw_scores[0]))), 2)
        syntax = round(float(max(1.0, min(5.0, raw_scores[1]))), 2)
        vocabulary = round(float(max(1.0, min(5.0, raw_scores[2]))), 2)
        grammar = round(float(max(1.0, min(5.0, raw_scores[3]))), 2)

        # Estimasi aspek pelengkap ELLIPSE
        phraseology = round((syntax + vocabulary) / 2.0, 2)
        conventions = round((syntax + grammar) / 2.0, 2)

        all_aspects = [cohesion, syntax, vocabulary, phraseology, grammar, conventions]
        overall_score = round(float(sum(all_aspects) / len(all_aspects)), 2)
        cefr = cls._map_score_to_cefr(overall_score)

        score_details = WritingScoreDetail(
            cohesion=cohesion,
            syntax=syntax,
            vocabulary=vocabulary,
            phraseology=phraseology,
            grammar=grammar,
            conventions=conventions,
            overall_score=overall_score,
            cefr_level=cefr,
        )

        # Generate kartu feedback
        feedback_items = []
        corrected_text = text
        if payload.generate_feedback:
            feedback_items, corrected_text = FeedbackService.generate_essay_feedback(
                text
            )

        return WritingAssessmentResponse(
            word_count=word_count,
            character_count=char_count,
            scores=score_details,
            feedback=feedback_items,
            corrected_text=corrected_text,
        )
