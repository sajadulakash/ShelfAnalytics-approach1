"""Orchestrator: Vision signals → Gemini classification for each image."""

import uuid
import logging
from pathlib import Path

from app import config
from app.catalog_service import rank_candidate_products
from app.models import ImageClassificationResult, ClassificationRecord
from app.vision_service import extract_signals
from app.gemini_service import classify_image

logger = logging.getLogger(__name__)


def _save_image(image_bytes: bytes, original_filename: str) -> Path:
    ext = Path(original_filename).suffix or ".jpg"
    dest = config.UPLOAD_DIR / f"{uuid.uuid4().hex}{ext}"
    dest.write_bytes(image_bytes)
    return dest


def _save_record(record: ClassificationRecord) -> None:
    log_file = config.RESULTS_DIR / "classification_log.jsonl"
    with open(log_file, "a") as f:
        f.write(record.model_dump_json() + "\n")


def classify_single(
    image_bytes: bytes,
    filename: str,
    candidate_labels: list[str],
    mime_type: str = "image/jpeg",
) -> ImageClassificationResult:
    """Full pipeline for one image: Vision → Gemini → result."""

    # 1. Save cropped image
    saved_path = _save_image(image_bytes, filename)

    # 2. Extract Vision signals
    try:
        signals = extract_signals(image_bytes)
    except Exception as e:
        logger.error("Vision API failed for %s: %s", filename, e)
        signals = {"ocr_text": "", "vision_labels": [], "vision_context": {}}

    ocr_text = signals["ocr_text"]
    vision_labels = signals["vision_labels"]
    vision_context = signals.get("vision_context", {})
    candidate_products = rank_candidate_products(
        candidate_labels=candidate_labels,
        ocr_text=ocr_text,
        vision_labels=vision_labels,
        vision_context=vision_context,
    )
    ranked_labels = [product["label"] for product in candidate_products if product.get("label")]
    effective_candidate_labels = ranked_labels or candidate_labels

    # 3. Gemini classification
    try:
        gemini_result = classify_image(
            image_bytes=image_bytes,
            ocr_text=ocr_text,
            vision_labels=vision_labels,
            vision_context=vision_context,
            candidate_labels=effective_candidate_labels,
            candidate_products=candidate_products,
            mime_type=mime_type,
        )
    except Exception as e:
        logger.error("Gemini classification failed for %s: %s", filename, e)
        gemini_result = {
            "predicted_label": "Unknown",
            "confidence": 0.0,
            "reason": f"Gemini error: {e}",
        }

    predicted_label = gemini_result["predicted_label"]
    confidence = gemini_result["confidence"]
    is_unknown = predicted_label == "Unknown"
    reason = gemini_result.get("reason")

    result = ImageClassificationResult(
        filename=filename,
        predicted_label=predicted_label,
        confidence=confidence,
        is_unknown=is_unknown,
        reason=reason,
        ocr_text=ocr_text,
        vision_labels=vision_labels,
    )

    # 4. Persist debug record
    record = ClassificationRecord(
        filename=filename,
        image_path=str(saved_path),
        ocr_text=ocr_text,
        vision_labels=vision_labels,
        predicted_label=predicted_label,
        confidence=confidence,
        is_unknown=is_unknown,
        reason=reason,
    )
    try:
        _save_record(record)
    except Exception as e:
        logger.error("Failed to save record for %s: %s", filename, e)

    return result
