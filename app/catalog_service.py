"""Catalog storage and aggregation for product training samples."""

from __future__ import annotations

import json
import re
import uuid
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

from app import config
from app.vision_service import extract_signals

CATALOG_SCHEMA_VERSION = 1
STOPWORDS = {
    "and",
    "are",
    "for",
    "from",
    "into",
    "label",
    "ml",
    "new",
    "not",
    "of",
    "pack",
    "product",
    "the",
    "this",
    "with",
}


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _slugify(text: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return slug or "product"


def _base_catalog() -> dict:
    return {
        "schema_version": CATALOG_SCHEMA_VERSION,
        "updated_at": _utc_now(),
        "products": [],
    }


def load_catalog() -> dict:
    if not config.PRODUCT_CATALOG_PATH.exists():
        return _base_catalog()

    with open(config.PRODUCT_CATALOG_PATH, "r", encoding="utf-8") as f:
        catalog = json.load(f)

    if "products" not in catalog or not isinstance(catalog["products"], list):
        catalog = _base_catalog()

    catalog.setdefault("schema_version", CATALOG_SCHEMA_VERSION)
    if not catalog.get("updated_at"):
        catalog["updated_at"] = _utc_now()
    return catalog


def save_catalog(catalog: dict) -> None:
    catalog["schema_version"] = CATALOG_SCHEMA_VERSION
    catalog["updated_at"] = _utc_now()
    with open(config.PRODUCT_CATALOG_PATH, "w", encoding="utf-8") as f:
        json.dump(catalog, f, ensure_ascii=False, indent=2)


def _fallback_product(label: str) -> dict:
    return {
        "label": label,
        "brand": "",
        "category": "",
        "packaging_types": [],
        "keywords": [label],
        "visual_cues": [],
        "variants": [],
        "training_samples": [],
        "aggregated_context": {},
        "source": "fallback",
    }


def get_candidate_products(candidate_labels: list[str]) -> list[dict]:
    catalog = load_catalog()
    indexed = {product["label"]: product for product in catalog["products"] if product.get("label")}
    return [indexed.get(label, _fallback_product(label)) for label in candidate_labels]


def _normalize_token(value: str) -> str:
    return re.sub(r"\s+", " ", value.strip().lower())


def _tokenize_text(text: str) -> set[str]:
    return {
        token
        for token in re.findall(r"[A-Za-z0-9][A-Za-z0-9&'/-]{1,}", text.lower())
        if token not in STOPWORDS
    }


def rank_candidate_products(
    candidate_labels: list[str],
    ocr_text: str,
    vision_labels: list[str],
    vision_context: dict | None,
    limit: int = 8,
) -> list[dict]:
    """Rank catalog products against the current image signals.

    This keeps Gemini focused on the most relevant stored label profiles
    instead of sending every product in the catalog every time.
    """

    products = get_candidate_products(candidate_labels)
    if not products:
        return []

    context = vision_context or {}
    ocr_tokens = _tokenize_text(ocr_text)
    current_labels = {_normalize_token(item) for item in vision_labels if item}
    current_packaging = {
        _normalize_token(item) for item in context.get("packaging_signals", []) if item
    }
    current_logos = {
        _normalize_token(item.get("description", ""))
        for item in context.get("logos", [])
        if item.get("description")
    }
    current_objects = {
        _normalize_token(item.get("name", ""))
        for item in context.get("objects", [])
        if item.get("name")
    }

    ranked = []
    for product in products:
        aggregate = product.get("aggregated_context", {})
        score = 0.0
        reasons = []

        keyword_matches = [
            keyword for keyword in product.get("keywords", [])
            if _normalize_token(keyword) in ocr_tokens or _normalize_token(keyword) in _normalize_token(ocr_text)
        ]
        if keyword_matches:
            score += 6 + len(keyword_matches) * 1.5
            reasons.append(f"keyword:{keyword_matches[:3]}")

        top_ocr_matches = [
            item["term"]
            for item in aggregate.get("top_ocr_terms", [])
            if _normalize_token(item.get("term", "")) in ocr_tokens
        ]
        if top_ocr_matches:
            score += min(10, len(top_ocr_matches) * 2.0)
            reasons.append(f"ocr:{top_ocr_matches[:4]}")

        label_matches = [
            item["value"]
            for item in aggregate.get("top_labels", [])
            if _normalize_token(item.get("value", "")) in current_labels
        ]
        if label_matches:
            score += min(8, len(label_matches) * 1.5)
            reasons.append(f"labels:{label_matches[:4]}")

        packaging_matches = [
            item["value"]
            for item in aggregate.get("packaging_signals", [])
            if _normalize_token(item.get("value", "")) in current_packaging
        ]
        if packaging_matches:
            score += min(8, len(packaging_matches) * 2.0)
            reasons.append(f"packaging:{packaging_matches[:3]}")

        logo_matches = [
            item["value"]
            for item in aggregate.get("top_logos", [])
            if _normalize_token(item.get("value", "")) in current_logos
        ]
        if logo_matches:
            score += min(12, len(logo_matches) * 4.0)
            reasons.append(f"logos:{logo_matches[:3]}")

        object_matches = [
            item["value"]
            for item in aggregate.get("top_objects", [])
            if _normalize_token(item.get("value", "")) in current_objects
        ]
        if object_matches:
            score += min(6, len(object_matches) * 1.5)
            reasons.append(f"objects:{object_matches[:4]}")

        if product.get("source") == "vision_training":
            sample_count = int(aggregate.get("sample_count", 0))
            if sample_count > 0:
                score += min(3.0, sample_count * 0.2)

        enriched = dict(product)
        enriched["catalog_match_score"] = round(score, 4)
        enriched["catalog_match_reasons"] = reasons
        ranked.append(enriched)

    ranked.sort(
        key=lambda item: (
            -float(item.get("catalog_match_score", 0.0)),
            item.get("label", ""),
        )
    )

    if ranked and float(ranked[0].get("catalog_match_score", 0.0)) > 0:
        return ranked[:limit]

    trained = [item for item in ranked if item.get("source") == "vision_training"]
    return (trained or ranked)[:limit]


def _save_training_image(image_bytes: bytes, label: str, original_filename: str) -> Path:
    label_dir = config.CATALOG_UPLOAD_DIR / _slugify(label)
    label_dir.mkdir(parents=True, exist_ok=True)
    ext = Path(original_filename).suffix or ".jpg"
    dest = label_dir / f"{uuid.uuid4().hex}{ext}"
    dest.write_bytes(image_bytes)
    return dest


def _top_counter_entries(counter: Counter, limit: int = 12) -> list[dict]:
    return [{"value": value, "count": count} for value, count in counter.most_common(limit)]


def _score_entries(records: list[tuple[str, float]], limit: int = 12) -> list[dict]:
    grouped: dict[str, list[float]] = defaultdict(list)
    for value, score in records:
        if value:
            grouped[value].append(float(score))

    ranked = sorted(
        (
            {
                "value": value,
                "count": len(scores),
                "avg_score": round(sum(scores) / len(scores), 4),
                "max_score": round(max(scores), 4),
            }
            for value, scores in grouped.items()
        ),
        key=lambda item: (-item["count"], -item["avg_score"], item["value"]),
    )
    return ranked[:limit]


def _aggregate_colors(samples: list[dict], limit: int = 8) -> list[dict]:
    grouped: dict[str, dict] = {}
    for sample in samples:
        for color in sample["vision_summary"].get("dominant_colors", []):
            hex_value = color.get("hex") or "#000000"
            entry = grouped.setdefault(
                hex_value,
                {
                    "hex": hex_value,
                    "rgb": color.get("rgb", {}),
                    "occurrences": 0,
                    "pixel_fraction_total": 0.0,
                    "score_total": 0.0,
                },
            )
            entry["occurrences"] += 1
            entry["pixel_fraction_total"] += float(color.get("pixel_fraction", 0.0))
            entry["score_total"] += float(color.get("score", 0.0))

    ranked = sorted(
        grouped.values(),
        key=lambda item: (-item["occurrences"], -item["pixel_fraction_total"], item["hex"]),
    )

    result = []
    for item in ranked[:limit]:
        result.append(
            {
                "hex": item["hex"],
                "rgb": item["rgb"],
                "occurrences": item["occurrences"],
                "avg_pixel_fraction": round(item["pixel_fraction_total"] / item["occurrences"], 4),
                "avg_score": round(item["score_total"] / item["occurrences"], 4),
            }
        )
    return result


def _extract_ocr_terms(texts: list[str], limit: int = 16) -> list[dict]:
    terms = Counter()
    for text in texts:
        for token in re.findall(r"[A-Za-z0-9][A-Za-z0-9&'/-]{1,}", text.lower()):
            if token not in STOPWORDS and not token.isdigit():
                terms[token] += 1
    return [{"term": term, "count": count} for term, count in terms.most_common(limit)]


def _sample_preview(sample: dict) -> dict:
    summary = sample["vision_summary"]
    return {
        "filename": sample["filename"],
        "image_path": sample["image_path"],
        "ocr_text": sample["ocr_text"],
        "vision_labels": sample["vision_labels"],
        "logos": [item["description"] for item in summary.get("logos", [])],
        "objects": [item["name"] for item in summary.get("objects", [])],
    }


def _aggregate_context(samples: list[dict]) -> dict:
    ocr_texts = [sample["ocr_text"] for sample in samples if sample.get("ocr_text")]
    document_texts = [
        sample["vision_summary"].get("document_text", "")
        for sample in samples
        if sample["vision_summary"].get("document_text")
    ]

    label_scores = []
    logo_scores = []
    object_scores = []
    landmark_scores = []
    web_entity_scores = []
    best_guess_counter = Counter()
    packaging_counter = Counter()

    for sample in samples:
        summary = sample["vision_summary"]
        packaging_counter.update(summary.get("packaging_signals", []))
        best_guess_counter.update(summary.get("best_guess_labels", []))
        label_scores.extend((item["description"], item.get("score", 0.0)) for item in summary.get("labels", []))
        logo_scores.extend((item["description"], item.get("score", 0.0)) for item in summary.get("logos", []))
        object_scores.extend((item["name"], item.get("score", 0.0)) for item in summary.get("objects", []))
        landmark_scores.extend((item["description"], item.get("score", 0.0)) for item in summary.get("landmarks", []))
        web_entity_scores.extend((item["description"], item.get("score", 0.0)) for item in summary.get("web_entities", []))

    safe_search_votes: dict[str, Counter] = defaultdict(Counter)
    total_faces = 0
    for sample in samples:
        safe_search = sample["vision_summary"].get("safe_search", {})
        for key, value in safe_search.items():
            safe_search_votes[key][value] += 1
        total_faces += len(sample["vision_summary"].get("faces", []))

    return {
        "sample_count": len(samples),
        "ocr_text_samples": ocr_texts[:10],
        "document_text_samples": document_texts[:10],
        "top_ocr_terms": _extract_ocr_terms(ocr_texts + document_texts),
        "top_labels": _score_entries(label_scores),
        "top_logos": _score_entries(logo_scores),
        "top_objects": _score_entries(object_scores),
        "top_landmarks": _score_entries(landmark_scores),
        "top_web_entities": _score_entries(web_entity_scores),
        "best_guess_labels": _top_counter_entries(best_guess_counter),
        "packaging_signals": _top_counter_entries(packaging_counter),
        "dominant_colors": _aggregate_colors(samples),
        "safe_search_majority": {
            key: votes.most_common(1)[0][0] for key, votes in safe_search_votes.items() if votes
        },
        "face_detection_count": total_faces,
        "image_previews": [_sample_preview(sample) for sample in samples[:5]],
    }


def _build_training_sample(image_bytes: bytes, label: str, filename: str) -> dict:
    saved_path = _save_training_image(image_bytes, label, filename)
    signals = extract_signals(image_bytes)
    return {
        "filename": filename,
        "image_path": str(saved_path),
        "captured_at": _utc_now(),
        "ocr_text": signals.get("ocr_text", ""),
        "vision_labels": signals.get("vision_labels", []),
        "vision_summary": signals.get("vision_context", {}),
        "vision_raw": signals.get("vision_raw", {}),
    }


def train_product(label: str, images: list[tuple[bytes, str]]) -> dict:
    catalog = load_catalog()
    product_map = {product["label"]: product for product in catalog["products"] if product.get("label")}
    existing = product_map.get(label)

    samples = existing.get("training_samples", []) if existing else []
    new_samples = [_build_training_sample(image_bytes, label, filename) for image_bytes, filename in images]
    samples.extend(new_samples)

    aggregated_context = _aggregate_context(samples)
    top_keywords = [item["term"] for item in aggregated_context["top_ocr_terms"][:12]]
    visual_cues = [item["value"] for item in aggregated_context["top_labels"][:8]]
    packaging_types = [item["value"] for item in aggregated_context["packaging_signals"][:6]]

    product_entry = {
        "label": label,
        "brand": existing.get("brand", "") if existing else "",
        "category": existing.get("category", "") if existing else "",
        "packaging_types": packaging_types,
        "keywords": top_keywords,
        "visual_cues": visual_cues,
        "variants": existing.get("variants", []) if existing else [],
        "source": "vision_training",
        "created_at": existing.get("created_at", _utc_now()) if existing else _utc_now(),
        "updated_at": _utc_now(),
        "training_samples": samples,
        "aggregated_context": aggregated_context,
    }

    if existing:
        for index, product in enumerate(catalog["products"]):
            if product.get("label") == label:
                catalog["products"][index] = product_entry
                break
    else:
        catalog["products"].append(product_entry)

    save_catalog(catalog)
    return {
        "label": label,
        "new_images_processed": len(new_samples),
        "total_training_images": len(samples),
        "catalog_path": str(config.PRODUCT_CATALOG_PATH),
        "aggregated_context": aggregated_context,
        "product": product_entry,
    }
