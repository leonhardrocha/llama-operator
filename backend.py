import base64
import io
import json
import os
import re
import tempfile
from functools import lru_cache
from typing import Any, cast

from fastapi import FastAPI, HTTPException
from huggingface_hub import get_token, snapshot_download
from mlx_vlm import generate, load
from mlx_vlm.prompt_utils import apply_chat_template
from PIL import Image
from PIL.Image import Image as PILImage
from pydantic import BaseModel
from dotenv import load_dotenv
import uvicorn

app = FastAPI()

load_dotenv()

DEFAULT_PROMPT = (
    "Analise este screenshot de interface. "
    "Gere uma representação ASCII dos elementos estruturais e liste "
    "as coordenadas exatas no formato: [Label] at (x, y, w, h). "
    "Use coordenadas de pixel baseadas na resolução original."
)

MODEL_ID = os.getenv(
    "MODEL_ID",
    "unsloth/Llama-4-Scout-17B-16E-Instruct-GGUF:Q2_K_XL"
    # "mlx-community/Llama-4-Scout-17B-16E-Instruct-4bit",
)
FALLBACK_MODEL_ID = os.getenv(
    "FALLBACK_MODEL_ID",
    "mlx-community/Qwen2-VL-2B-Instruct-4bit",
)
HF_TOKEN = os.getenv("HUGGINGFACE_HUB_TOKEN") or get_token()
MAX_NEW_TOKENS = int(os.getenv("MAX_NEW_TOKENS", "500"))
TEMPERATURE = float(os.getenv("TEMPERATURE", "0.0"))
IMAGE_SHRINK_FACTOR = float(os.getenv("IMAGE_SHRINK_FACTOR", "1.0"))


@lru_cache(maxsize=1)
def get_model_components():
    load_kwargs = {}
    if HF_TOKEN:
        load_kwargs["token"] = HF_TOKEN

    candidates = [MODEL_ID]
    if FALLBACK_MODEL_ID and FALLBACK_MODEL_ID not in candidates:
        candidates.append(FALLBACK_MODEL_ID)

    last_exc = None
    for candidate in candidates:
        try:
            print(f"Carregando modelo MLX {candidate}...")
            model_source = candidate

            # Workaround para incompatibilidade de schema no config do Llama-4:
            # attn_temperature_tuning vem como int (ex.: 4), mas o parser atual
            # espera bool.
            if "Llama-4-Scout" in candidate:
                model_source = snapshot_download(
                    repo_id=candidate,
                    token=HF_TOKEN,
                )
                config_path = os.path.join(model_source, "config.json")
                if os.path.exists(config_path):
                    with open(config_path, "r", encoding="utf-8") as f:
                        cfg = json.load(f)

                    text_cfg = cfg.get("text_config")
                    if isinstance(text_cfg, dict):
                        value = text_cfg.get("attn_temperature_tuning")
                        if isinstance(value, int):
                            print(
                                "Aplicando patch no config do Llama-4: "
                                "text_config.attn_temperature_tuning "
                                f"{value} (int) -> {bool(value)} (bool)"
                            )
                            text_cfg["attn_temperature_tuning"] = bool(value)
                            with open(config_path, "w", encoding="utf-8") as f:
                                json.dump(cfg, f, ensure_ascii=False, indent=2)

            return load(model_source, **load_kwargs)
        except Exception as exc:
            print(f"Falha ao carregar {candidate}: {exc}")
            last_exc = exc

    if last_exc:
        raise last_exc
    raise RuntimeError("Nenhum modelo candidato foi carregado.")


class ScreenshotData(BaseModel):
    image_base64: str
    image_shrink_factor: float | None = None


def resize_image_n_times_smaller(image: PILImage, n: float) -> PILImage:
    """Resize image to be n times smaller in each dimension."""
    if n <= 1:
        return image

    new_w = max(1, int(round(image.width / n)))
    new_h = max(1, int(round(image.height / n)))
    return image.resize((new_w, new_h), Image.Resampling.LANCZOS)


def call_vision_llm(image_pil: PILImage, prompt: str = DEFAULT_PROMPT) -> str:
    """Executa a inferência com MLX-VLM para mapear a GUI."""
    model, processor = get_model_components()
    if prompt is None:
        prompt = DEFAULT_PROMPT
    formatted_prompt = apply_chat_template(
        processor,
        model.config,
        prompt,
        num_images=1,
    )

    with tempfile.NamedTemporaryFile(suffix=".png") as temp_image:
        image_pil.save(temp_image.name)
        result = generate(
            model=model,
            processor=cast(Any, processor),
            prompt=cast(str, formatted_prompt),
            image=[temp_image.name],
            max_tokens=MAX_NEW_TOKENS,
            temperature=TEMPERATURE,
            verbose=False,
        )
    return getattr(result, "text", str(result)).strip()


def parse_ascii_to_json(text: str):
    pattern = r"\[(\w+)\]\s+at\s+\((\d+),\s+(\d+),\s+(\d+),\s+(\d+)\)"
    matches = re.findall(pattern, text)
    return [
        {
            "label": match[0],
            "x": int(match[1]),
            "y": int(match[2]),
            "w": int(match[3]),
            "h": int(match[4]),
        }
        for match in matches
    ]


@app.post("/process-gui")
async def process_gui(data: ScreenshotData):
    try:
        img_data = base64.b64decode(data.image_base64.split(",")[-1])
        image = Image.open(io.BytesIO(img_data)).convert("RGB")
        original_width, original_height = image.width, image.height

        shrink_factor = data.image_shrink_factor
        if shrink_factor is None:
            shrink_factor = IMAGE_SHRINK_FACTOR
        image = resize_image_n_times_smaller(image, shrink_factor)

        raw_output = call_vision_llm(image)
        elements = parse_ascii_to_json(raw_output)

        return {
            "status": "success",
            "ascii_map": raw_output,
            "elements": elements,
            "resolution": {"width": image.width, "height": image.height},
            "original_resolution": {
                "width": original_width,
                "height": original_height,
            },
            "image_shrink_factor": shrink_factor,
            "model": MODEL_ID,
        }
    except Exception as exc:
        print(f"Erro no processamento: {exc}")
        raise HTTPException(
            status_code=500,
            detail=f"Erro ao processar imagem com o modelo MLX local: {exc}",
        ) from exc


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
