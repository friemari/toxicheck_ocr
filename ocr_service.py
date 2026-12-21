"""HTTP API ToxiCheck для распознавания этикеток и нормализации состава."""

import base64
import time
from pathlib import Path
from typing import List, Optional

import cv2
import numpy as np
import pytesseract
from fastapi import FastAPI
from pydantic import BaseModel

import ingredient_matcher as im
import review_store as rs
import hazard_detector as hz
import ingredient_db as idb
from label_boundaries import extract_allergens_block, extract_composition_block

app = FastAPI(title="ToxiCheck OCR + Matching Service")


TESSERACT_LANG = "rus"
TESSERACT_CONFIG = "--oem 3 --psm 6"


CONFIDENCE_RETAKE_THRESHOLD = 0.45
MAX_IMAGE_DIMENSION = 2000


INGREDIENT_DICTIONARY, ALIAS_LOOKUP = idb.load_ingredient_catalog()


hz.DANGEROUS_E_CODES = idb.load_banned_additives()


class RecognizeContext(BaseModel):
    product_id: Optional[str] = None
    source: Optional[str] = None


class RecognizeRequest(BaseModel):
    request_id: str
    image: str  # base64-encoded JPEG/PNG
    image_format: str = "jpeg"
    locale: str = "ru"
    context: Optional[RecognizeContext] = None


class OcrBlock(BaseModel):
    raw_text: str
    ocr_confidence: float


class MatchedIngredient(BaseModel):
    token_raw: str
    canonical_name: str
    match_score: float
    is_e_code: bool


    matched_surface: Optional[str] = None
    ingredient_id: Optional[str] = None
    e_code: Optional[str] = None
    category: Optional[str] = None


class HazardFlag(BaseModel):
    """Модель ответа для найденного потенциально опасного E-кода."""
    token_raw: str
    e_code: str
    canonical_name: str
    certainty: str  # "high" | "needs_verification"


class ErrorBlock(BaseModel):
    code: str
    message: str


class RecognizeResponse(BaseModel):
    request_id: str
    status: str  # "success" | "needs_retake" | "error"
    processing_time_ms: int
    ocr: Optional[OcrBlock] = None
    extracted_composition: Optional[str] = None
    extracted_allergens: Optional[str] = None
    ingredients: Optional[List[MatchedIngredient]] = None
    unmatched_tokens: Optional[List[str]] = None
    flagged_hazards: List[HazardFlag] = []  # ВСЕГДА заполняется, если есть


    queued_for_review: int = 0  # сколько токенов из этого запроса ушло в очередь на ревью
    retake_reason: Optional[str] = None
    error: Optional[ErrorBlock] = None


class ReviewItem(BaseModel):
    review_id: str
    request_id: str
    token_raw: str
    candidate_canonical_name: str
    match_score: float
    was_accepted: bool
    is_hazard: bool = False


class LabelReviewRequest(BaseModel):
    review_id: str
    is_correct: bool
    corrected_canonical_name: Optional[str] = None  # если is_correct=False, можно сразу указать правильный вариант


class LabelReviewResponse(BaseModel):
    review_id: str
    status: str
    message: str


class ManualCorrectionRequest(BaseModel):
    request_id: str
    token_raw: str
    corrected_canonical_name: str


class ManualCorrectionResponse(BaseModel):
    status: str
    message: str


def decode_base64_image(base64_string: str) -> Optional[np.ndarray]:
    try:
        image_bytes = base64.b64decode(base64_string)
        image_array = np.frombuffer(image_bytes, dtype=np.uint8)
        return cv2.imdecode(image_array, cv2.IMREAD_COLOR)
    except Exception:
        return None


def preprocess_for_ocr(image: np.ndarray) -> np.ndarray:
    """Применяет baseline: оттенки серого и ограничение размера кадра."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    height, width = gray.shape[:2]
    longest_side = max(height, width)
    if longest_side > MAX_IMAGE_DIMENSION:
        scale = MAX_IMAGE_DIMENSION / longest_side
        gray = cv2.resize(
            gray,
            (round(width * scale), round(height * scale)),
            interpolation=cv2.INTER_AREA,
        )
    return gray


def reconstruct_text_from_data(data: dict) -> str:
    lines: dict = {}
    for i, word in enumerate(data["text"]):
        if not word.strip():
            continue
        key = (data["block_num"][i], data["par_num"][i], data["line_num"][i])
        lines.setdefault(key, []).append(word)
    return "\n".join(" ".join(words) for words in lines.values())


def run_ocr(gray_image: np.ndarray) -> tuple:
    data = pytesseract.image_to_data(
        gray_image, lang=TESSERACT_LANG, config=TESSERACT_CONFIG,
        output_type=pytesseract.Output.DICT,
    )
    raw_text = reconstruct_text_from_data(data)
    confidences = [int(c) for c in data["conf"] if c not in ("-1", -1)]
    mean_confidence = round(sum(confidences) / len(confidences) / 100, 3) if confidences else 0.0
    return raw_text, mean_confidence


@app.get("/health")
def health_check():
    return {
        "status": "ok",
        "dictionary_size": len(INGREDIENT_DICTIONARY),
        "pending_reviews": rs.count_pending_reviews(),
    }


@app.post("/recognize", response_model=RecognizeResponse)
def recognize(request: RecognizeRequest) -> RecognizeResponse:
    start_time = time.time()

    image = decode_base64_image(request.image)
    if image is None:
        return RecognizeResponse(
            request_id=request.request_id,
            status="error",
            processing_time_ms=round((time.time() - start_time) * 1000),
            error=ErrorBlock(code="IMAGE_UNREADABLE", message="Не удалось декодировать изображение"),
        )

    try:


        processed_gray = preprocess_for_ocr(image)
        raw_text, confidence = run_ocr(processed_gray)
    except Exception as exc:
        return RecognizeResponse(
            request_id=request.request_id,
            status="error",
            processing_time_ms=round((time.time() - start_time) * 1000),
            error=ErrorBlock(code="INTERNAL_ERROR", message=str(exc)),
        )


    hazard_findings = hz.detect_hazards(raw_text)
    flagged_hazards = [HazardFlag(**h) for h in hazard_findings]


    needs_verification = [h for h in hazard_findings if h["certainty"] == "needs_verification"]
    if needs_verification:
        review_candidates_from_hazards = [
            {
                "token_raw": h["token_raw"],
                "candidate_canonical_name": h["canonical_name"],
                "match_score": 0.5,  # синтетическое значение — здесь не по общей шкале score,

                "was_accepted": False,
            }
            for h in needs_verification
        ]
        rs.add_review_candidates(request.request_id, review_candidates_from_hazards, is_hazard=True)

    if confidence < CONFIDENCE_RETAKE_THRESHOLD:
        return RecognizeResponse(
            request_id=request.request_id,
            status="needs_retake",
            processing_time_ms=round((time.time() - start_time) * 1000),
            ocr=OcrBlock(raw_text=raw_text, ocr_confidence=confidence),
            flagged_hazards=flagged_hazards,  # не теряем даже при плохом фото
            retake_reason=f"Низкая уверенность распознавания ({confidence:.2f} < {CONFIDENCE_RETAKE_THRESHOLD}). "
                          f"Попросите пользователя переснять фото при лучшем освещении, ближе к тексту состава.",
        )

    composition = extract_composition_block(raw_text)
    allergens = extract_allergens_block(raw_text)

    match_result = im.match_composition(composition, INGREDIENT_DICTIONARY, alias_lookup=ALIAS_LOOKUP)
    matched_ingredients = [MatchedIngredient(**m) for m in match_result["ingredients"]]


    review_ids = rs.add_review_candidates(request.request_id, match_result["review_candidates"])

    return RecognizeResponse(
        request_id=request.request_id,
        status="success",
        processing_time_ms=round((time.time() - start_time) * 1000),
        ocr=OcrBlock(raw_text=raw_text, ocr_confidence=confidence),
        extracted_composition=composition,
        extracted_allergens=allergens,
        ingredients=matched_ingredients,
        unmatched_tokens=match_result["unmatched_tokens"],
        flagged_hazards=flagged_hazards,
        queued_for_review=len(review_ids) + len(needs_verification),
    )


@app.get("/review/pending", response_model=List[ReviewItem])
def get_pending_reviews(limit: int = 20):
    """Отдаёт очередь токенов, где эвристика сама не уверена (score в
    середине диапазона) — быстро посмотреть и сказать да/нет через
    /review/label. Не общий лог всех токенов, а именно спорные случаи."""
    return rs.get_pending_reviews(limit=limit)


@app.post("/review/label", response_model=LabelReviewResponse)
def label_review(request: LabelReviewRequest) -> LabelReviewResponse:
    """Разметка одного элемента очереди. Если is_correct=False, можно сразу
    указать corrected_canonical_name — тогда получится не один обучающий
    пример, а два: 'это сопоставление неверное' + 'а вот это верное'."""
    result = rs.label_review(
        request.review_id, request.is_correct, request.corrected_canonical_name
    )
    if result is None:
        return LabelReviewResponse(
            review_id=request.review_id, status="not_found",
            message="Элемент очереди не найден — возможно, уже размечен или review_id неверный.",
        )
    return LabelReviewResponse(
        review_id=request.review_id, status="labeled",
        message="Записано в decision_tree.training_data.",
    )


@app.post("/correct", response_model=ManualCorrectionResponse)
def correct_ingredient(request: ManualCorrectionRequest) -> ManualCorrectionResponse:
    """Сохраняет ручное исправление ингредиента."""
    rs.add_manual_correction(request.request_id, request.token_raw, request.corrected_canonical_name)
    return ManualCorrectionResponse(
        status="ok", message="Правка сохранена в decision_tree.training_data.",
    )
