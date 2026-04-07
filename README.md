# llama-operator

FastAPI service that receives a base64 screenshot, runs a local **MLX** vision
model (Apple Silicon friendly), and returns:

- raw model output (`ascii_map`)
- parsed UI elements (`elements`) in `[Label] at (x, y, w, h)` format

## Runtime

- macOS Apple Silicon (M-series)
- Python `>=3.12`
- MLX backend via `mlx-vlm`

## Default model

The backend currently uses:

- `unsloth/Llama-4-Scout-17B-16E-Instruct-GGUF:Q2_K_XL`

You can override with `MODEL_ID`, for example:

- `mlx-community/Qwen2-VL-2B-Instruct-4bit`

## Setup

```bash
uv venv
source .venv/bin/activate
uv pip install -e .
```

If the model is gated or rate-limited, authenticate with Hugging Face:

```bash
export HUGGINGFACE_HUB_TOKEN="hf_..."
```

## Run

```bash
python backend.py
```

Server URL:

- `http://0.0.0.0:8000`

Model loading is **lazy** (first request to `/process-gui` downloads/loads the model).

## API

### POST `/process-gui`

Request JSON:

```json
{
	"image_base64": "data:image/png;base64,...",
	"image_shrink_factor": 2
}
```

- `image_shrink_factor` is optional. When set to `2`, the image is reduced to half
  the original width and height before inference; `4` reduces each dimension to
  one quarter.

Response JSON (shape):

```json
{
	"status": "success",
	"ascii_map": "...",
	"elements": [
		{ "label": "Button", "x": 120, "y": 220, "w": 88, "h": 30 }
	],
	"resolution": { "width": 720, "height": 450 },
	"original_resolution": { "width": 1440, "height": 900 },
	"image_shrink_factor": 2,
	"model": "unsloth/Llama-4-Scout-17B-16E-Instruct-GGUF:Q2_K_XL"
}
```

## Quick test

Encode an image and call the endpoint:

```bash
BASE64_IMAGE=$(.venv/bin/python - <<'PY'
import base64
with open('screenshot.png', 'rb') as f:
		print('data:image/png;base64,' + base64.b64encode(f.read()).decode())
PY
)

curl -X POST "http://localhost:8000/process-gui" \
	-H "Content-Type: application/json" \
	-d "{\"image_base64\": \"$BASE64_IMAGE\", \"image_shrink_factor\": 2}"
```

## Environment variables

- `MODEL_ID`: MLX model repo id
- `FALLBACK_MODEL_ID`: fallback model id if primary model fails to load
- `MAX_NEW_TOKENS`: generation length (default: `500`)
- `TEMPERATURE`: generation temperature (default: `0.0`)
- `IMAGE_SHRINK_FACTOR`: default image downscale factor before inference (default: `1.0`)

## Notes

- First inference can take longer due to model download/load.
- The backend patches `text_config.attn_temperature_tuning` if a Llama-4 config is
  downloaded with an incompatible integer value.
- If access errors happen, verify token and model permissions on Hugging Face.
