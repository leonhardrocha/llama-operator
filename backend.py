import base64
import io
import os
import re
import tempfile
from functools import lru_cache
from typing import Any, cast

from fastapi import FastAPI, HTTPException
from huggingface_hub import get_token
from mlx_vlm import generate, load
from mlx_vlm.prompt_utils import apply_chat_template
from PIL import Image
from PIL.Image import Image as PILImage
from pydantic import BaseModel
from dotenv import load_dotenv
import uvicorn

app = FastAPI()

load_dotenv()

MODEL_ID = os.getenv(
    "MODEL_ID",
    "mlx-community/Llama-4-Scout-17B-16E-Instruct-4bit",
)
HF_TOKEN = os.getenv("HUGGINGFACE_HUB_TOKEN") or get_token()
MAX_NEW_TOKENS = int(os.getenv("MAX_NEW_TOKENS", "500"))
TEMPERATURE = float(os.getenv("TEMPERATURE", "0.0"))


@lru_cache(maxsize=1)
def get_model_components():
    print(f"Carregando modelo MLX {MODEL_ID}...")
    load_kwargs = {}
    if HF_TOKEN:
        load_kwargs["token"] = HF_TOKEN
    return load(MODEL_ID, **load_kwargs)


class ScreenshotData(BaseModel):
    image_base64: str


def call_vision_llm(image_pil: PILImage) -> str:
    """Executa a inferência com MLX-VLM para mapear a GUI."""
    model, processor = get_model_components()
    prompt = (
        "Analise este screenshot de interface. "
        "Gere uma representação ASCII dos elementos estruturais e liste "
        "as coordenadas exatas no formato: [Label] at (x, y, w, h). "
        "Use coordenadas de pixel baseadas na resolução original."
    )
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

        raw_output = call_vision_llm(image)
        elements = parse_ascii_to_json(raw_output)

        return {
            "status": "success",
            "ascii_map": raw_output,
            "elements": elements,
            "resolution": {"width": image.width, "height": image.height},
            "model": MODEL_ID,
        }
    except Exception as exc:
        print(f"Erro no processamento: {exc}")
        raise HTTPException(
            status_code=500,
            detail="Erro ao processar imagem com o modelo MLX local.",
        ) from exc


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
