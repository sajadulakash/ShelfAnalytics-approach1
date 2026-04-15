"""Google Cloud Vision API helpers for OCR and richer product signals."""

from __future__ import annotations

from google.cloud import vision
from google.protobuf.json_format import MessageToDict

LIKELIHOOD_NAMES = {
    0: "UNKNOWN",
    1: "VERY_UNLIKELY",
    2: "UNLIKELY",
    3: "POSSIBLE",
    4: "LIKELY",
    5: "VERY_LIKELY",
}
PACKAGING_HINTS = {
    "bottle",
    "plastic bottle",
    "glass bottle",
    "bottle cap",
    "box",
    "carton",
    "cup",
    "jar",
    "label",
    "package",
    "packaging and labeling",
    "packet",
    "plastic",
    "pouch",
    "wrapper",
}


def _get_client() -> vision.ImageAnnotatorClient:
    return vision.ImageAnnotatorClient()


def _vertex_list(vertices) -> list[dict]:
    points = []
    for vertex in vertices:
        item = {}
        if hasattr(vertex, "x"):
            item["x"] = float(vertex.x)
        if hasattr(vertex, "y"):
            item["y"] = float(vertex.y)
        if hasattr(vertex, "z") and getattr(vertex, "z", None):
            item["z"] = float(vertex.z)
        if hasattr(vertex, "latitude") and getattr(vertex, "latitude", None):
            item["latitude"] = float(vertex.latitude)
        if hasattr(vertex, "longitude") and getattr(vertex, "longitude", None):
            item["longitude"] = float(vertex.longitude)
        points.append(item)
    return points


def _bounding_poly(poly) -> list[dict]:
    if getattr(poly, "vertices", None):
        return _vertex_list(poly.vertices)
    if getattr(poly, "normalized_vertices", None):
        return _vertex_list(poly.normalized_vertices)
    return []


def _image_features() -> list[vision.Feature]:
    feature_types = [
        vision.Feature.Type.TEXT_DETECTION,
        vision.Feature.Type.DOCUMENT_TEXT_DETECTION,
        vision.Feature.Type.LABEL_DETECTION,
        vision.Feature.Type.LOGO_DETECTION,
        vision.Feature.Type.OBJECT_LOCALIZATION,
        vision.Feature.Type.IMAGE_PROPERTIES,
        vision.Feature.Type.CROP_HINTS,
        vision.Feature.Type.WEB_DETECTION,
        vision.Feature.Type.SAFE_SEARCH_DETECTION,
        vision.Feature.Type.LANDMARK_DETECTION,
        vision.Feature.Type.FACE_DETECTION,
    ]
    return [vision.Feature(type_=feature_type) for feature_type in feature_types]


def _safe_search_summary(annotation) -> dict:
    if not annotation:
        return {}

    return {
        "adult": LIKELIHOOD_NAMES.get(int(annotation.adult), "UNKNOWN"),
        "spoof": LIKELIHOOD_NAMES.get(int(annotation.spoof), "UNKNOWN"),
        "medical": LIKELIHOOD_NAMES.get(int(annotation.medical), "UNKNOWN"),
        "violence": LIKELIHOOD_NAMES.get(int(annotation.violence), "UNKNOWN"),
        "racy": LIKELIHOOD_NAMES.get(int(annotation.racy), "UNKNOWN"),
    }


def _face_summary(faces) -> list[dict]:
    summaries = []
    for face in faces:
        summaries.append(
            {
                "detection_confidence": round(float(face.detection_confidence), 4),
                "landmarking_confidence": round(float(face.landmarking_confidence), 4),
                "bounding_poly": _bounding_poly(face.bounding_poly),
                "fd_bounding_poly": _bounding_poly(face.fd_bounding_poly),
                "joy_likelihood": LIKELIHOOD_NAMES.get(int(face.joy_likelihood), "UNKNOWN"),
                "sorrow_likelihood": LIKELIHOOD_NAMES.get(int(face.sorrow_likelihood), "UNKNOWN"),
                "anger_likelihood": LIKELIHOOD_NAMES.get(int(face.anger_likelihood), "UNKNOWN"),
                "surprise_likelihood": LIKELIHOOD_NAMES.get(int(face.surprise_likelihood), "UNKNOWN"),
                "under_exposed_likelihood": LIKELIHOOD_NAMES.get(int(face.under_exposed_likelihood), "UNKNOWN"),
                "blurred_likelihood": LIKELIHOOD_NAMES.get(int(face.blurred_likelihood), "UNKNOWN"),
                "headwear_likelihood": LIKELIHOOD_NAMES.get(int(face.headwear_likelihood), "UNKNOWN"),
            }
        )
    return summaries


def _document_languages(full_text_annotation) -> list[dict]:
    languages = []
    if not full_text_annotation:
        return languages

    for page in full_text_annotation.pages:
        page_languages = getattr(page.property, "detected_languages", [])
        for language in page_languages:
            languages.append(
                {
                    "language_code": language.language_code,
                    "confidence": round(float(language.confidence), 4),
                }
            )
    return languages


def extract_signals(image_bytes: bytes) -> dict:
    """Run a multi-feature Vision annotation request on raw image bytes."""

    client = _get_client()
    image = vision.Image(content=image_bytes)
    request = vision.AnnotateImageRequest(image=image, features=_image_features())
    response = client.annotate_image(request=request)

    if response.error.message:
        raise RuntimeError(f"Vision error: {response.error.message}")

    ocr_text = ""
    if response.text_annotations:
        ocr_text = response.text_annotations[0].description.strip()
    elif response.full_text_annotation.text:
        ocr_text = response.full_text_annotation.text.strip()

    vision_labels = [label.description for label in response.label_annotations]
    packaging_signals = sorted(
        {
            item
            for item in vision_labels
            if item and item.lower() in PACKAGING_HINTS
        }
    )

    dominant_colors = []
    if response.image_properties_annotation.dominant_colors.colors:
        for color in response.image_properties_annotation.dominant_colors.colors:
            dominant_colors.append(
                {
                    "rgb": {
                        "red": int(color.color.red),
                        "green": int(color.color.green),
                        "blue": int(color.color.blue),
                    },
                    "hex": "#{:02x}{:02x}{:02x}".format(
                        int(color.color.red),
                        int(color.color.green),
                        int(color.color.blue),
                    ),
                    "score": round(float(color.score), 4),
                    "pixel_fraction": round(float(color.pixel_fraction), 4),
                }
            )

    summary = {
        "ocr_text": ocr_text,
        "document_text": response.full_text_annotation.text.strip() if response.full_text_annotation.text else "",
        "text_annotations": [
            {
                "description": annotation.description,
                "bounding_poly": _bounding_poly(annotation.bounding_poly),
            }
            for annotation in response.text_annotations[1:25]
        ],
        "document_languages": _document_languages(response.full_text_annotation),
        "labels": [
            {
                "description": label.description,
                "score": round(float(label.score), 4),
                "topicality": round(float(label.topicality), 4),
            }
            for label in response.label_annotations
        ],
        "logos": [
            {
                "description": logo.description,
                "score": round(float(logo.score), 4),
                "bounding_poly": _bounding_poly(logo.bounding_poly),
            }
            for logo in response.logo_annotations
        ],
        "objects": [
            {
                "name": obj.name,
                "score": round(float(obj.score), 4),
                "bounding_poly": _bounding_poly(obj.bounding_poly),
            }
            for obj in response.localized_object_annotations
        ],
        "dominant_colors": dominant_colors,
        "crop_hints": [
            {
                "bounding_poly": _bounding_poly(hint.bounding_poly),
                "confidence": round(float(hint.confidence), 4),
                "importance_fraction": round(float(hint.importance_fraction), 4),
            }
            for hint in response.crop_hints_annotation.crop_hints
        ],
        "web_entities": [
            {
                "description": entity.description,
                "score": round(float(entity.score), 4),
                "entity_id": entity.entity_id,
            }
            for entity in response.web_detection.web_entities
        ],
        "best_guess_labels": [item.label for item in response.web_detection.best_guess_labels],
        "safe_search": _safe_search_summary(response.safe_search_annotation),
        "landmarks": [
            {
                "description": landmark.description,
                "score": round(float(landmark.score), 4),
                "bounding_poly": _bounding_poly(landmark.bounding_poly),
            }
            for landmark in response.landmark_annotations
        ],
        "faces": _face_summary(response.face_annotations),
        "packaging_signals": packaging_signals,
    }

    raw_annotations = MessageToDict(
        response._pb,
        preserving_proto_field_name=True,
    )

    return {
        "ocr_text": ocr_text,
        "vision_labels": vision_labels,
        "vision_context": summary,
        "vision_raw": raw_annotations,
    }
