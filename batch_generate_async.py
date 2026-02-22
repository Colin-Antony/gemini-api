"""
Batch async image generation with Gemini 3 Pro Image.

- Provide an array of prompts in the main block.
- Optionally provide 0–2 reference images (paths).
- Runs requests concurrently via asyncio.
- Saves generated PNGs into ./output with embedded metadata.
- Filenames are sortable in prompt submission order.
"""

from __future__ import annotations

import asyncio
import io
import os
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from PIL import Image
from PIL import PngImagePlugin
from google import genai
from google.genai import types


MODEL_ID = "gemini-3-pro-image-preview"
OUTPUT_DIR = "output"


def _prepare_png_info(metadata: dict[str, Any]) -> PngImagePlugin.PngInfo:
    info = PngImagePlugin.PngInfo()
    for k, v in metadata.items():
        # PNG text chunks are strings
        info.add_text(str(k), str(v))
    return info


def _response_parts(response: Any) -> list[Any]:
    # google-genai responses have differed across versions; handle common shapes.
    if getattr(response, "candidates", None):
        cand0 = response.candidates[0]
        content = getattr(cand0, "content", None)
        parts = getattr(content, "parts", None)
        if parts:
            return list(parts)
    if getattr(response, "parts", None):
        return list(response.parts)
    return []


def _extract_part_image_bytes(part: Any) -> bytes | None:
    if getattr(part, "inline_data", None) is not None:
        inline = part.inline_data
        data = getattr(inline, "data", None)
        if data:
            return data
    as_image = getattr(part, "as_image", None)
    if callable(as_image):
        try:
            img = as_image()
            if img:
                buf = io.BytesIO()
                img.save(buf, format="PNG")
                return buf.getvalue()
        except Exception:
            return None
    return None


@dataclass(frozen=True)
class GenerationResult:
    prompt_index: int
    prompt: str
    saved_images: list[str]
    text_parts: list[str]
    error: str | None = None


def _generate_one_sync(
    *,
    client: genai.Client,
    prompt_index: int,
    prompt: str,
    reference_images: list[str],
    batch_id: str,
    aspect_ratio: str,
    resolution: str,
    output_dir: str,
) -> GenerationResult:
    # Validate reference images (0–2)
    if len(reference_images) > 2:
        raise ValueError("reference_images must contain 0, 1, or 2 paths.")

    pil_refs: list[Image.Image] = []
    for p in reference_images:
        if not os.path.exists(p):
            raise FileNotFoundError(f"Reference image not found: {p}")
        pil_refs.append(Image.open(p))

    contents: list[Any] = [prompt, *pil_refs]

    response = client.models.generate_content(
        model=MODEL_ID,
        contents=contents,
        config=types.GenerateContentConfig(
            response_modalities=["TEXT", "IMAGE"],
            image_config=types.ImageConfig(
                aspect_ratio=aspect_ratio,
                image_size=resolution,
            ),
        ),
    )

    parts = _response_parts(response)
    text_parts: list[str] = []
    saved_images: list[str] = []

    for part in parts:
        txt = getattr(part, "text", None)
        if txt is not None:
            text_parts.append(str(txt))

    # Save images (may be 0..N per prompt)
    for img_idx, part in enumerate(parts):
        image_bytes = _extract_part_image_bytes(part)
        if not image_bytes:
            continue

        now = datetime.now()
        # Sortable naming by prompt order, then image index
        filename = f"gemini_batch_{batch_id}_{prompt_index:04d}_{img_idx:03d}.png"
        filepath = str(Path(output_dir) / filename)

        # Build and embed metadata
        metadata = {
            "model": MODEL_ID,
            "batch_id": batch_id,
            "prompt_index": prompt_index,
            "prompt": prompt,
            "reference_images": ",".join([Path(p).name for p in reference_images]),
            "aspect_ratio": aspect_ratio,
            "resolution": resolution,
            "generated_at": now.isoformat(),
            "filename": filename,
            "response_text": "\n".join(text_parts).strip(),
        }
        pnginfo = _prepare_png_info(metadata)

        img = Image.open(io.BytesIO(image_bytes))
        img.save(filepath, format="PNG", pnginfo=pnginfo)
        saved_images.append(filepath)

    return GenerationResult(
        prompt_index=prompt_index,
        prompt=prompt,
        saved_images=saved_images,
        text_parts=text_parts,
        error=None,
    )


async def generate_batch(
    *,
    prompts: list[str],
    reference_images: list[str] | None = None,
    aspect_ratio: str = "5:4",
    resolution: str = "2K",
    max_concurrency: int = 4,
    output_dir: str = OUTPUT_DIR,
) -> list[GenerationResult]:
    reference_images = reference_images or []
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    load_dotenv()
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise ValueError("GEMINI_API_KEY not found. Put it in your .env file.")

    client = genai.Client(api_key=api_key)
    batch_id = datetime.now().strftime("%Y%m%d_%H%M%S_%f")

    sem = asyncio.Semaphore(max_concurrency)

    async def run_one(i: int, p: str) -> GenerationResult:
        async with sem:
            try:
                return await asyncio.to_thread(
                    _generate_one_sync,
                    client=client,
                    prompt_index=i,
                    prompt=p,
                    reference_images=reference_images,
                    batch_id=batch_id,
                    aspect_ratio=aspect_ratio,
                    resolution=resolution,
                    output_dir=output_dir,
                )
            except Exception as e:
                return GenerationResult(
                    prompt_index=i,
                    prompt=p,
                    saved_images=[],
                    text_parts=[],
                    error=str(e),
                )

    tasks = [run_one(i, p) for i, p in enumerate(prompts)]
    results = await asyncio.gather(*tasks)

    # Return in prompt submission order (even if tasks finished out of order)
    results.sort(key=lambda r: r.prompt_index)
    return results


if __name__ == "__main__":
    # ---- Inputs you edit ----
    PROMPTS = [
        "A clean product photo of a coffee mug on a white background, studio lighting.",
        "A cinematic portrait photo with dramatic lighting and shallow depth of field.",
        "A watercolor illustration of a small cabin in snowy mountains at sunrise.",
    ]

    # Provide 0, 1, or 2 reference images (optional):
    # REFERENCE_IMAGES = []
    # REFERENCE_IMAGES = ["person1.png"]
    REFERENCE_IMAGES = ["person1.png", "person2.png"]

    ASPECT_RATIO = "5:4"  # "1:1","2:3","3:2","3:4","4:3","4:5","5:4","9:16","16:9","21:9"
    RESOLUTION = "2K"     # "1K", "2K", "4K"
    MAX_CONCURRENCY = 4
    # -------------------------

    results_ = asyncio.run(
        generate_batch(
            prompts=PROMPTS,
            reference_images=REFERENCE_IMAGES,
            aspect_ratio=ASPECT_RATIO,
            resolution=RESOLUTION,
            max_concurrency=MAX_CONCURRENCY,
            output_dir=OUTPUT_DIR,
        )
    )

    # Print a compact summary and the saved file paths
    ok = 0
    for r in results_:
        if r.error:
            print(f"[{r.prompt_index}] ERROR: {r.error}")
            continue
        ok += 1
        print(f"[{r.prompt_index}] saved {len(r.saved_images)} image(s)")
        for p in r.saved_images:
            print(f"  - {p}")

    print(f"\nDone. Successful prompts: {ok}/{len(results_)}")
