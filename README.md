# ShelfAnalytics

ShelfAnalytics is a FastAPI-based shelf image analysis application. It detects products in a raw shelf image using a local YOLO model, crops the detected regions, then classifies each crop using Google Cloud Vision signals and Google Gemini 2.5 Flash. It also supports building a product catalog from training images to improve classification accuracy over time.

## What It Does

1. **Shelf Detection** — Upload a raw shelf image. A YOLO model (`models/best.pt`) detects product bounding boxes and produces individual crop images.
2. **Product Classification** — Each crop is sent through a two-stage pipeline:
   - **Google Cloud Vision** extracts OCR text, labels, logos, objects, dominant colors, web entities, packaging signals, safe search, landmarks, faces, and crop hints.
   - **Google Gemini 2.5 Flash** receives the image, all Vision signals, and ranked candidate product profiles, then returns a closed-set classification with confidence and reasoning.
3. **Catalog Training** — Upload labeled product images via the Catalog Builder UI. Vision signals are extracted and aggregated into a product profile stored in `data/product_catalog.json`. During classification, catalog profiles are ranked against the current image signals and sent to Gemini for context-aware matching.
4. **Catalog-Aware Ranking** — Before calling Gemini, the system scores each catalog product against the current image using keyword overlap, OCR term matches, Vision label similarity, logo matches, packaging signal alignment, and object overlap. The top-ranked profiles are sent to Gemini to keep the prompt focused and accurate.

## Architecture

```
┌──────────────┐     ┌───────────────────┐     ┌──────────────────┐
│  Web UI      │────▶│  FastAPI (main.py) │────▶│  YOLO Detection  │
│  index.html  │     │                   │     │  detection_service│
│  catalog_    │     │  /detect-shelf    │     └──────────────────┘
│  builder.html│     │  /classify-*      │              │
└──────────────┘     │  /catalog/train   │     ┌────────▼─────────┐
                     └───────────────────┘     │  classifier.py   │
                              │                │  (orchestrator)   │
                              │                └────────┬─────────┘
                              │                ┌────────▼─────────┐
                              │                │  vision_service   │
                              │                │  (Cloud Vision)   │
                              │                └────────┬─────────┘
                              │                ┌────────▼─────────┐
                              │                │  gemini_service   │
                              │                │  (Gemini 2.5 Flash)│
                              │                └────────┬─────────┘
                              │                ┌────────▼─────────┐
                              │                │  catalog_service  │
                              │                │  (ranking + store)│
                              │                └──────────────────┘
```

## Project Structure

```text
app/
  main.py                FastAPI routes, CORS, static file serving, error handling
  detection_service.py   YOLO model loading, inference, crop extraction, annotated image generation
  classifier.py          Orchestrates Vision → catalog ranking → Gemini classification per image
  vision_service.py      Google Cloud Vision multi-feature annotation (OCR, labels, logos, objects, colors, web, etc.)
  gemini_service.py      Gemini 2.5 Flash closed-set classifier with system prompt and profile injection
  catalog_service.py     Product catalog CRUD, training sample aggregation, candidate ranking by signal overlap
  config.py              Paths, API keys, model name, default labels, directory setup
  models.py              Pydantic models for all request/response schemas

static/
  index.html             Shelf detector UI (upload → detect → classify workflow)
  catalog_builder.html   Product catalog training UI (upload labeled images)

data/
  product_catalog.json   Trained product profiles with aggregated Vision context

models/
  best.pt                YOLO model weights for shelf product detection

run.py                   Entry point (uvicorn on port 8001 with hot reload)
requirements.txt         Python dependencies
```

## Key Files in Detail

| File | Purpose |
|------|---------|
| `app/config.py` | Sets `GOOGLE_APPLICATION_CREDENTIALS`, Gemini API key, model paths, upload/result directories, and default candidate labels |
| `app/detection_service.py` | Loads YOLO model lazily, runs inference with configurable confidence/IoU thresholds, draws green bounding boxes, returns annotated image + crop list |
| `app/vision_service.py` | Sends 11 feature types to Cloud Vision in a single request (TEXT, DOCUMENT_TEXT, LABEL, LOGO, OBJECT, IMAGE_PROPERTIES, CROP_HINTS, WEB, SAFE_SEARCH, LANDMARK, FACE), parses all annotations into a structured summary |
| `app/gemini_service.py` | Builds a prompt with candidate labels, stored product profiles (including aggregated OCR terms, logos, colors, packaging hints), the current image, and Vision signals; parses Gemini JSON response; enforces 60% confidence threshold |
| `app/classifier.py` | Ties together Vision signal extraction, catalog ranking, and Gemini classification; saves debug records to `results/classification_log.jsonl` |
| `app/catalog_service.py` | Loads/saves product catalog JSON, builds training samples with full Vision extraction, aggregates across samples (top OCR terms, labels, logos, objects, colors, packaging, web entities), ranks candidates against current image signals with weighted scoring |
| `app/models.py` | Pydantic schemas: `ImageClassificationResult`, `ClassificationResponse`, `DetectionBox`, `DetectedCrop`, `CropClassificationResult`, `ShelfDetectionResponse`, `ShelfClassificationResponse`, `DetectionClassificationResponse` |

## Setup

### Prerequisites

- Python 3.10+
- A Google Cloud project with the Vision API enabled
- A Google Cloud service account JSON key
- A Gemini API key

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Dependencies

- `fastapi` / `uvicorn` — web framework and ASGI server
- `ultralytics` — YOLO model inference
- `opencv-python` / `Pillow` — image processing
- `google-cloud-vision` — Cloud Vision API client
- `google-genai` — Gemini API client
- `pydantic` — data validation and serialization
- `python-multipart` — file upload parsing

### Configuration

Credentials and paths are set in `app/config.py`:
- `GOOGLE_APPLICATION_CREDENTIALS` — path to your GCP service account JSON
- `GEMINI_API_KEY` — your Gemini API key
- `GEMINI_MODEL` — model name (default: `gemini-2.5-flash`)
- `YOLO_MODEL_PATH` — path to YOLO weights (default: `models/best.pt`)

**Important:** Do not commit private credentials. The Google credentials JSON and model file should be excluded via `.gitignore`.

## Run

```bash
python run.py
```

The app starts on **http://localhost:8001** with hot reload enabled.

### Pages

| URL | Description |
|-----|-------------|
| `/` | Shelf detector UI |
| `/catalog-builder` | Product catalog training UI |
| `/health` | Health check endpoint |

## API Reference

### `GET /health`
Returns `{"status": "ok"}`.

### `GET /product-catalog`
Returns the full product catalog JSON from `data/product_catalog.json`.

### `POST /detect-shelf`
Upload a raw shelf image. Returns detected bounding boxes, cropped images (as base64), an annotated detection image, and a `run_id` for subsequent classification.

| Parameter | Type | Description |
|-----------|------|-------------|
| `image` | file | Raw shelf image |
| `labels` | form (optional) | Comma-separated candidate labels |

### `POST /classify-detected-crops`
Classify all crops from a previous detection run.

| Parameter | Type | Description |
|-----------|------|-------------|
| `run_id` | form | Run ID from `/detect-shelf` |

Returns per-crop classification results, label counts, unknown count, and missing labels.

### `POST /classify-products`
Upload one or more pre-cropped product images for direct classification (without detection).

| Parameter | Type | Description |
|-----------|------|-------------|
| `images` | files | One or more cropped product images |
| `labels` | form (optional) | Comma-separated candidate labels |

### `POST /catalog/train-product`
Upload 1–5 labeled images to train/update a product catalog entry. Extracts Vision signals, aggregates context, and saves to the catalog.

| Parameter | Type | Description |
|-----------|------|-------------|
| `label` | form | Product label name |
| `images` | files | 1–5 images of the product |

## Classification Pipeline

For each crop image, the classification pipeline runs these steps:

1. **Save** the crop image to `uploads/cropped/`.
2. **Extract Vision signals** — 11 feature types from Google Cloud Vision (OCR, labels, logos, objects, colors, web entities, packaging cues, etc.).
3. **Rank catalog products** — Score each candidate product profile against the current image signals using keyword/OCR/label/logo/packaging/object overlap. Top 8 ranked products are sent to Gemini.
4. **Gemini classification** — Send the image, OCR text, Vision labels, full Vision context, and ranked product profiles to Gemini 2.5 Flash. Gemini returns a JSON object with `predicted_label`, `confidence`, and `reason`.
5. **Confidence threshold** — If confidence < 60%, the label is set to "Unknown".
6. **Log** the result to `results/classification_log.jsonl`.

## Storage Layout

```text
uploads/
  raw/            Original shelf images
  detections/     Annotated detection images with bounding boxes
  cropped/        Individual product crop images
  catalog/        Training images organized by product label slug

results/
  classification_log.jsonl   Debug log of all classification results
  runs/                      Run manifests (JSON) linking detection to crops

data/
  product_catalog.json       Trained product profiles
```

## Notes

- Classification can be slow because each crop calls both Google Cloud Vision and Gemini sequentially. A shelf image with many detections will take proportionally longer.
- The catalog ranking step reduces Gemini prompt size by sending only the top 8 most relevant product profiles instead of the entire catalog.
- The YOLO model uses default confidence threshold 0.25 and IoU threshold 0.45.
- Run manifests in `results/runs/` allow the two-step detect-then-classify workflow with separate API calls.
