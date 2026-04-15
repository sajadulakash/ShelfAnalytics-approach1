"""FastAPI application – Product Classification Service."""

import base64
import logging
import json
import uuid
from pathlib import Path
from collections import Counter
from fastapi import FastAPI, File, Form, UploadFile, HTTPException
from fastapi.responses import JSONResponse, FileResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from app import config
from app.catalog_service import load_catalog, train_product
from app.models import (
    ClassificationResponse,
    DetectionBox,
    CropClassificationResult,
    DetectedCrop,
    ShelfDetectionResponse,
    ShelfClassificationResponse,
)
from app.classifier import classify_single
from app.detection_service import detect_and_crop_products

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="ShelfAnalytics – Product Classification Service",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

STATIC_DIR = Path(__file__).resolve().parent.parent / "static"
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


# ---------- Global error handler ----------
@app.exception_handler(Exception)
async def global_exception_handler(request, exc):
    logger.exception("Unhandled error: %s", exc)
    return JSONResponse(
        status_code=500,
        content={"error": "Internal server error", "detail": str(exc)},
    )


# ---------- Health check ----------
@app.get("/health")
async def health():
    return {"status": "ok"}


# ---------- Frontend ----------
@app.get("/")
async def root():
    return FileResponse(str(STATIC_DIR / "index.html"))


@app.get("/catalog-builder")
async def catalog_builder():
    return FileResponse(str(STATIC_DIR / "catalog_builder.html"))





@app.get("/product-catalog")
async def product_catalog():
    return load_catalog()


def _resolve_candidate_labels(labels: str | None) -> list[str]:
    if labels and labels.strip():
        return [l.strip() for l in labels.split(",") if l.strip()]

    catalog_labels = [product["label"] for product in load_catalog()["products"] if product.get("label")]
    if catalog_labels:
        return catalog_labels

    return config.DEFAULT_LABELS


def _safe_stem(name: str) -> str:
    return "".join(ch for ch in Path(name).stem if ch.isalnum() or ch in ("-", "_")) or "image"


def _write_bytes(target: Path, payload: bytes) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(payload)


def _public_upload_url(path: Path) -> str:
    rel = path.relative_to(config.BASE_DIR / "uploads")
    return f"/uploads/{rel.as_posix()}"


def _run_manifest_path(run_id: str) -> Path:
    return config.RUNS_DIR / f"{run_id}.json"


def _write_manifest(run_id: str, payload: dict) -> None:
    _run_manifest_path(run_id).write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")


def _read_manifest(run_id: str) -> dict:
    path = _run_manifest_path(run_id)
    if not path.exists():
        raise HTTPException(status_code=404, detail=f"Run not found: {run_id}")
    return json.loads(path.read_text(encoding="utf-8"))


# ---------- Classification endpoint ----------
@app.post("/classify-products", response_model=ClassificationResponse)
async def classify_products(
    images: list[UploadFile] = File(..., description="One or more cropped product images"),
    labels: str = Form(
        default=None,
        description="Comma-separated candidate labels. Omit to use defaults.",
    ),
):
    """Classify each uploaded cropped product image into a predefined label."""

    if not images:
        raise HTTPException(status_code=400, detail="No images provided.")

    candidate_labels = _resolve_candidate_labels(labels)

    if not candidate_labels:
        raise HTTPException(status_code=400, detail="Candidate label list is empty.")

    results = []
    for upload in images:
        try:
            image_bytes = await upload.read()
            if not image_bytes:
                raise ValueError("Empty file")

            mime = upload.content_type or "image/jpeg"
            result = classify_single(
                image_bytes=image_bytes,
                filename=upload.filename or "unknown.jpg",
                candidate_labels=candidate_labels,
                mime_type=mime,
            )
            results.append(result)
        except Exception as e:
            logger.error("Error processing %s: %s", upload.filename, e)
            from app.models import ImageClassificationResult
            results.append(ImageClassificationResult(
                filename=upload.filename or "unknown.jpg",
                predicted_label="Unknown",
                confidence=0.0,
                is_unknown=True,
                reason=f"Processing error: {e}",
            ))

    # Aggregated counts
    label_counter = Counter(r.predicted_label for r in results if not r.is_unknown)
    unknown_count = sum(1 for r in results if r.is_unknown)

    return ClassificationResponse(
        total_images=len(results),
        results=results,
        label_counts=dict(label_counter),
        unknown_count=unknown_count,
    )


@app.post("/detect-shelf", response_model=ShelfDetectionResponse)
async def detect_shelf(
    image: UploadFile = File(..., description="One raw shelf image with multiple products"),
    labels: str = Form(default=None, description="Optional comma-separated candidate labels."),
):
    if image is None:
        raise HTTPException(status_code=400, detail="No image provided.")

    image_bytes = await image.read()
    if not image_bytes:
        raise HTTPException(status_code=400, detail="Uploaded image is empty.")

    base_name = _safe_stem(image.filename or "shelf")
    run_id = uuid.uuid4().hex[:10]
    raw_name = f"{base_name}-{run_id}.jpg"
    raw_path = config.RAW_UPLOAD_DIR / raw_name
    _write_bytes(raw_path, image_bytes)

    try:
        detection_bytes, detection_crops = detect_and_crop_products(image_bytes=image_bytes)
    except FileNotFoundError as e:
        raise HTTPException(status_code=500, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Detection failed: {e}")

    detection_name = f"{base_name}-{run_id}-detected.jpg"
    detection_path = config.DETECTION_DIR / detection_name
    _write_bytes(detection_path, detection_bytes)

    candidate_labels = _resolve_candidate_labels(labels)
    existing_labels = sorted(candidate_labels)

    detected_crops: list[DetectedCrop] = []
    manifest_crops: list[dict] = []

    for idx, crop in enumerate(detection_crops, start=1):
        crop_name = f"{base_name}-{run_id}-crop-{idx:03d}.jpg"
        crop_path = config.UPLOAD_DIR / crop_name
        _write_bytes(crop_path, crop.image_bytes)

        detected_crops.append(
            DetectedCrop(
                crop_filename=crop_name,
                crop_url=_public_upload_url(crop_path),
                crop_image_b64=base64.b64encode(crop.image_bytes).decode(),
                bbox=DetectionBox(**crop.bbox),
            )
        )
        manifest_crops.append(
            {
                "crop_filename": crop_name,
                "crop_path": str(crop_path),
                "bbox": crop.bbox,
            }
        )

    _write_manifest(
        run_id,
        {
            "run_id": run_id,
            "raw_filename": image.filename or raw_name,
            "candidate_labels": candidate_labels,
            "existing_labels": existing_labels,
            "detection_image_url": _public_upload_url(detection_path),
            "crops": manifest_crops,
        },
    )

    return ShelfDetectionResponse(
        run_id=run_id,
        raw_filename=image.filename or raw_name,
        detection_image_url=_public_upload_url(detection_path),
        detection_image_b64=base64.b64encode(detection_bytes).decode(),
        total_detections=len(detected_crops),
        crops=detected_crops,
        existing_labels=existing_labels,
    )


@app.post("/classify-detected-crops", response_model=ShelfClassificationResponse)
async def classify_detected_crops(
    run_id: str = Form(..., description="Run ID returned by /detect-shelf"),
):
    manifest = _read_manifest(run_id)
    candidate_labels = manifest.get("candidate_labels", [])
    existing_labels = manifest.get("existing_labels", candidate_labels)
    manifest_crops = manifest.get("crops", [])

    if not manifest_crops:
        return ShelfClassificationResponse(
            run_id=run_id,
            total_detections=0,
            classifications=[],
            label_counts={},
            unknown_count=0,
            existing_labels=existing_labels,
            missing_labels=sorted(existing_labels),
        )

    classification_results: list[CropClassificationResult] = []
    label_counter: Counter[str] = Counter()
    unknown_count = 0

    for crop in manifest_crops:
        crop_name = crop["crop_filename"]
        crop_path = Path(crop["crop_path"])
        bbox = crop["bbox"]

        crop_b64 = ""
        if not crop_path.exists():
            classified_label = "Unknown"
            confidence = 0.0
            is_unknown = True
            reason = f"Crop file missing: {crop_path.name}"
        else:
            crop_b64 = base64.b64encode(crop_path.read_bytes()).decode()
            try:
                classified = classify_single(
                    image_bytes=crop_path.read_bytes(),
                    filename=crop_name,
                    candidate_labels=candidate_labels,
                    mime_type="image/jpeg",
                )
                classified_label = classified.predicted_label
                confidence = classified.confidence
                is_unknown = classified.is_unknown
                reason = classified.reason
            except Exception as e:
                logger.error("Crop classification failed for %s: %s", crop_name, e)
                classified_label = "Unknown"
                confidence = 0.0
                is_unknown = True
                reason = f"Processing error: {e}"

        if is_unknown:
            unknown_count += 1
        else:
            label_counter[classified_label] += 1

        classification_results.append(
            CropClassificationResult(
                crop_filename=crop_name,
                crop_url=_public_upload_url(crop_path),
                crop_image_b64=crop_b64,
                bbox=DetectionBox(**bbox),
                predicted_label=classified_label,
                confidence=confidence,
                is_unknown=is_unknown,
                reason=reason,
            )
        )

    missing_labels = sorted([label for label in existing_labels if label_counter.get(label, 0) == 0])

    return ShelfClassificationResponse(
        run_id=run_id,
        total_detections=len(classification_results),
        classifications=classification_results,
        label_counts=dict(label_counter),
        unknown_count=unknown_count,
        existing_labels=existing_labels,
        missing_labels=missing_labels,
    )


@app.post("/catalog/train-product")
async def train_product_catalog_entry(
    label: str = Form(..., description="Human-readable product label"),
    images: list[UploadFile] = File(..., description="One to five images of the same product"),
):
    clean_label = label.strip()
    if not clean_label:
        raise HTTPException(status_code=400, detail="Label is required.")

    if not images:
        raise HTTPException(status_code=400, detail="At least one image is required.")

    if len(images) > 5:
        raise HTTPException(status_code=400, detail="You can upload at most 5 images per product.")

    payloads = []
    for upload in images:
        image_bytes = await upload.read()
        if not image_bytes:
            raise HTTPException(status_code=400, detail=f"Empty file: {upload.filename}")
        payloads.append((image_bytes, upload.filename or "unknown.jpg"))

    training_result = train_product(clean_label, payloads)
    return {
        "message": "Product catalog entry updated.",
        "label": training_result["label"],
        "new_images_processed": training_result["new_images_processed"],
        "total_training_images": training_result["total_training_images"],
        "catalog_path": training_result["catalog_path"],
        "aggregated_context": training_result["aggregated_context"],
    }


# ---------- Serve uploaded images (must be AFTER all route definitions) ----------
UPLOADS_DIR = config.BASE_DIR / "uploads"
app.mount("/uploads", StaticFiles(directory=str(UPLOADS_DIR)), name="uploads")
