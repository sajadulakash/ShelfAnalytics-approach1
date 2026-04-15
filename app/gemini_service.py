"""Gemini-based closed-set product classifier."""

from __future__ import annotations

import json

from google import genai
from google.genai import types

from app import config

client = genai.Client(api_key=config.GEMINI_API_KEY)

_SYSTEM_PROMPT = """\
You are a product classification assistant. You receive:
1. A cropped product image.
2. OCR text extracted from the image.
3. Vision label descriptions from Google Cloud Vision.
4. Rich Vision context JSON from the current image.
5. A list of allowed product labels and their stored product profiles.

Your task:
- Choose EXACTLY ONE label from the allowed list that best matches the product.
- Use the stored product profile as reference context. A profile may contain OCR terms, logos, objects, colors, packaging hints, and examples gathered from prior training images of the same label.
- Treat higher `catalog_match_score` values as stronger retrieval hints, but still verify them against the current image before deciding.
- Pay very close attention to packaging type differences. Labels may differ only by packaging (for example Packet vs Jar, Bottle vs Refill, Pouch vs Box). Use the visible shape, container type, and packaging material in the current image before relying on text alone.
- If the current image is blurry or side-view, compare it against the product profile and use the profile only when it agrees with the visible cues.
- If you are not confident enough (< 60% confidence), choose "Unknown".
- Return ONLY valid JSON with no extra text, in this exact format:
{
  "predicted_label": "<label or Unknown>",
  "confidence": <float 0.0-1.0>,
  "reason": "<one sentence explanation>"
}
"""


def _prompt_product_profiles(candidate_products: list[dict] | None, candidate_labels: list[str]) -> list[dict]:
    if not candidate_products:
        return [{"label": label} for label in candidate_labels]

    prompt_profiles = []
    for product in candidate_products:
        aggregate = product.get("aggregated_context", {})
        prompt_profiles.append(
            {
                "label": product.get("label"),
                "brand": product.get("brand", ""),
                "category": product.get("category", ""),
                "packaging_types": product.get("packaging_types", []),
                "keywords": product.get("keywords", []),
                "visual_cues": product.get("visual_cues", []),
                "variants": product.get("variants", []),
                "catalog_match_score": product.get("catalog_match_score", 0.0),
                "catalog_match_reasons": product.get("catalog_match_reasons", []),
                "catalog_context": {
                    "sample_count": aggregate.get("sample_count", 0),
                    "top_ocr_terms": aggregate.get("top_ocr_terms", [])[:12],
                    "top_labels": aggregate.get("top_labels", [])[:10],
                    "top_logos": aggregate.get("top_logos", [])[:8],
                    "top_objects": aggregate.get("top_objects", [])[:10],
                    "dominant_colors": aggregate.get("dominant_colors", [])[:8],
                    "best_guess_labels": aggregate.get("best_guess_labels", [])[:8],
                    "packaging_signals": aggregate.get("packaging_signals", [])[:8],
                },
            }
        )
    return prompt_profiles


def classify_image(
    image_bytes: bytes,
    ocr_text: str,
    vision_labels: list[str],
    candidate_labels: list[str],
    mime_type: str = "image/jpeg",
    vision_context: dict | None = None,
    candidate_products: list[dict] | None = None,
) -> dict:
    """Ask Gemini to classify a single cropped product image."""

    prompt_profiles = _prompt_product_profiles(candidate_products, candidate_labels)
    user_prompt = (
        f"Allowed product labels:\n{json.dumps(candidate_labels, ensure_ascii=False)}\n\n"
        f"Stored product profiles:\n{json.dumps(prompt_profiles, ensure_ascii=False)}\n\n"
        f"OCR text from this image:\n{ocr_text or '(none)'}\n\n"
        f"Vision labels:\n{json.dumps(vision_labels, ensure_ascii=False)}\n\n"
        f"Rich Vision context for this image:\n{json.dumps(vision_context or {}, ensure_ascii=False)}\n\n"
        "Based on the image and the signals above, classify this product. "
        "Return ONLY the JSON object."
    )

    image_part = types.Part.from_bytes(data=image_bytes, mime_type=mime_type)

    response = client.models.generate_content(
        model=config.GEMINI_MODEL,
        contents=[image_part, user_prompt],
        config=types.GenerateContentConfig(system_instruction=_SYSTEM_PROMPT),
    )

    text = response.text.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[1] if "\n" in text else text[3:]
        if text.endswith("```"):
            text = text[:-3].strip()

    result = json.loads(text)

    if result.get("predicted_label") not in candidate_labels:
        result["predicted_label"] = "Unknown"

    conf = float(result.get("confidence", 0.0))
    result["confidence"] = max(0.0, min(1.0, conf))

    if result["confidence"] < 0.6 and result["predicted_label"] != "Unknown":
        result["reason"] = f"Low confidence ({result['confidence']:.2f}). " + result.get("reason", "")
        result["predicted_label"] = "Unknown"

    return result
