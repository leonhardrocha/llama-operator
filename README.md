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

- `mlx-community/Llama-4-Scout-17B-16E-Instruct-4bit`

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
	"image_base64": "data:image/png;base64,..."
}
```

Response JSON (shape):

```json
{
	"status": "success",
	"ascii_map": "...",
	"elements": [
		{ "label": "Button", "x": 120, "y": 220, "w": 88, "h": 30 }
	],
	"resolution": { "width": 1440, "height": 900 },
	"model": "mlx-community/Llama-4-Scout-17B-16E-Instruct-4bit"
}
```

## Quick test

Encode an image and call the endpoint:

```bash
BASE64_IMAGE=$(python - <<'PY'
import base64
with open('screenshot.png', 'rb') as f:
		print('data:image/png;base64,' + base64.b64encode(f.read()).decode())
PY
)

curl -X POST "http://localhost:8000/process-gui" \
	-H "Content-Type: application/json" \
	-d "{\"image_base64\": \"$BASE64_IMAGE\"}"
```

## Environment variables

- `MODEL_ID`: MLX model repo id
- `MAX_NEW_TOKENS`: generation length (default: `500`)
- `TEMPERATURE`: generation temperature (default: `0.0`)

## Notes

- First inference can take longer due to model download/load.
- If access errors happen, verify token and model permissions on Hugging Face.
