"""Авторазметка изображений через VLM.

Переписано с семинарского qwen_label_image.ipynb под OpenAI-совместимый API,
чтобы не держать Qwen2.5-VL локально в 4-bit на 6 ГБ. Два бэкенда: api (любой
OpenAI-совместимый эндпоинт: прокси, GitHub Models, vLLM/Ollama) и local
(Qwen2.5-VL через transformers, как в семинаре, флаг --backend local).

Ключ и адрес берутся из переменных окружения VLM_API_KEY / VLM_BASE_URL /
VLM_MODEL (или одноимённых флагов).

Задачи: caption даёт описание картинки {"image","text"}; bbox ищет номера и
возвращает {"image","objects":[{"label","bbox"}]}, bbox нормирован [x0,y0,x1,y1] в долях.
"""

import argparse
import base64
import json
import mimetypes
import os
import sys
import time
from pathlib import Path

IMG_EXT = (".jpg", ".jpeg", ".png", ".webp", ".bmp")

CAPTION_PROMPT = (
    "Опиши изображение кратко и информативно. Укажи: главные объекты, действия, сцену. "
    "Ответь одним-двумя предложениями на русском языке."
)

BBOX_PROMPT = (
    "Найди на изображении автомобильные номерные знаки (license plates). "
    "Верни СТРОГО JSON без пояснений в формате: "
    '{"objects":[{"label":"license_plate","bbox":[x0,y0,x1,y1]}]}, '
    "где координаты НОРМИРОВАНЫ в доли [0..1] относительно ширины и высоты "
    "(x0,y0 это левый верх, x1,y1 правый низ). Если номеров нет, верни {\"objects\":[]}."
)


def list_images(image_dir, limit):
    files = [p for p in sorted(image_dir.iterdir())
             if p.is_file() and p.suffix.lower() in IMG_EXT]
    return files[:limit] if limit else files


def image_to_data_url(path):
    mime = mimetypes.guess_type(str(path))[0] or "image/jpeg"
    b64 = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{b64}"


def make_api_client(base_url, api_key):
    try:
        from openai import OpenAI
    except ImportError:
        sys.exit("Нужен пакет openai: pip install openai")
    return OpenAI(base_url=base_url, api_key=api_key)


def api_label_one(client, model, prompt, data_url, max_tokens, retries=4):
    # бесплатные эндпоинты лимитируют запросы в минуту, поэтому ретраим с бэкоффом
    for attempt in range(retries):
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=[{
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {"url": data_url}},
                    ],
                }],
                max_tokens=max_tokens,
                temperature=0.0,
            )
            return resp.choices[0].message.content.strip()
        except Exception:
            if attempt == retries - 1:
                raise
            time.sleep(3 * 2 ** attempt)


def make_local_model(model_dir, load_in_4bit):
    """Локальный Qwen2.5-VL через transformers; model_dir это путь до скачанной модели."""
    import torch
    from transformers import Qwen2VLForConditionalGeneration, AutoProcessor

    kwargs = dict(torch_dtype=torch.float16, device_map="auto")
    if load_in_4bit:
        from transformers import BitsAndBytesConfig
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16
        )
    model = Qwen2VLForConditionalGeneration.from_pretrained(model_dir, **kwargs)
    processor = AutoProcessor.from_pretrained(model_dir)
    return model, processor


def local_label_one(model, processor, prompt, image_path, max_tokens):
    from qwen_vl_utils import process_vision_info

    messages = [{
        "role": "user",
        "content": [
            {"type": "image", "image": str(image_path)},
            {"type": "text", "text": prompt},
        ],
    }]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    image_inputs, video_inputs = process_vision_info(messages)
    inputs = processor(text=[text], images=image_inputs, videos=video_inputs,
                       padding=True, return_tensors="pt").to(model.device)
    gen = model.generate(**inputs, max_new_tokens=max_tokens, do_sample=False)
    trimmed = [out[len(inp):] for inp, out in zip(inputs.input_ids, gen)]
    return processor.batch_decode(trimmed, skip_special_tokens=True)[0].strip()


def parse_bbox_json(raw):
    # модель иногда оборачивает ответ в ```json ... ```, поэтому берём
    # содержимое от первой { до последней }
    s = raw.strip()
    if s.startswith("```"):
        s = s.strip("`")
        s = s[s.find("{"):]
    start, end = s.find("{"), s.rfind("}")
    if start == -1 or end == -1:
        return []
    try:
        return json.loads(s[start:end + 1]).get("objects", [])
    except json.JSONDecodeError:
        return []


def to_yolo_txt(objects, class_id=0):
    # нормированный [x0,y0,x1,y1] в строки YOLO "cls xc yc w h"
    lines = []
    for o in objects:
        bb = o.get("bbox")
        if not bb or len(bb) != 4:
            continue
        x0, y0, x1, y1 = bb
        x0, x1 = sorted((x0, x1))
        y0, y1 = sorted((y0, y1))
        xc, yc, w, h = (x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0
        lines.append(f"{class_id} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description="VLM auto-labeling (OpenAI-compatible proxy or local Qwen-VL)")
    ap.add_argument("--image_dir", required=True)
    ap.add_argument("--out", default="dataset.jsonl")
    ap.add_argument("--task", choices=["caption", "bbox"], default="caption")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--max_tokens", type=int, default=512)
    ap.add_argument("--backend", choices=["api", "local"], default="api")
    ap.add_argument("--base_url", default=os.getenv("VLM_BASE_URL"))
    ap.add_argument("--api_key", default=os.getenv("VLM_API_KEY"))
    ap.add_argument("--model", default=os.getenv("VLM_MODEL"))
    ap.add_argument("--model_dir", default="./models/qwen2.5_vlm_2b")
    ap.add_argument("--load_in_4bit", action="store_true")
    ap.add_argument("--yolo_labels_dir", default=None,
                    help="если задан и task=bbox, рядом пишет YOLO .txt на каждое изображение")
    ap.add_argument("--resume", action="store_true",
                    help="дописывать в существующий --out, пропуская уже размеченные изображения")
    ap.add_argument("--sleep", type=float, default=0.0,
                    help="пауза в секундах между запросами (чтобы не упираться в лимиты API)")
    ap.add_argument("--retries", type=int, default=4,
                    help="сколько раз повторять запрос при ошибке/лимите")
    args = ap.parse_args()

    image_dir = Path(args.image_dir)
    if not image_dir.is_dir():
        sys.exit(f"Нет каталога с изображениями: {image_dir}")
    images = list_images(image_dir, args.limit)
    if not images:
        sys.exit(f"В {image_dir} не найдено изображений {IMG_EXT}")

    prompt = CAPTION_PROMPT if args.task == "caption" else BBOX_PROMPT

    if args.backend == "api":
        if not (args.base_url and args.api_key and args.model):
            sys.exit("Для backend=api задайте VLM_BASE_URL, VLM_API_KEY, VLM_MODEL "
                     "(env или флаги --base_url/--api_key/--model).")
        client = make_api_client(args.base_url, args.api_key)
        label = lambda img: api_label_one(client, args.model, prompt,
                                          image_to_data_url(img), args.max_tokens, args.retries)
    else:
        model, processor = make_local_model(args.model_dir, args.load_in_4bit)
        label = lambda img: local_label_one(model, processor, prompt, img, args.max_tokens)

    yolo_dir = Path(args.yolo_labels_dir) if args.yolo_labels_dir else None
    if yolo_dir:
        yolo_dir.mkdir(parents=True, exist_ok=True)

    done = set()
    if args.resume and Path(args.out).exists():
        with open(args.out, encoding="utf-8") as f:
            for line in f:
                try:
                    done.add(json.loads(line)["image"])
                except (json.JSONDecodeError, KeyError):
                    pass
        print(f"resume: уже размечено {len(done)}, дописываем остаток")

    n_ok = 0
    with open(args.out, "a" if args.resume else "w", encoding="utf-8") as f:
        for i, img in enumerate(images, 1):
            if str(img) in done:
                continue
            print(f"[{i}/{len(images)}] {img.name}")
            try:
                raw = label(img)
            except Exception as e:
                # одна картинка не размечена, идём дальше, не роняя весь прогон
                print(f"  ! ошибка: {e}")
                continue

            if args.task == "caption":
                rec = {"image": str(img), "text": raw}
            else:
                objects = parse_bbox_json(raw)
                rec = {"image": str(img), "objects": objects}
                if yolo_dir:
                    (yolo_dir / f"{img.stem}.txt").write_text(
                        to_yolo_txt(objects), encoding="utf-8"
                    )
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            n_ok += 1
            if args.sleep:
                time.sleep(args.sleep)

    print(f"Готово (+{n_ok}) -> {args.out}"
          + (f" (+ YOLO .txt в {yolo_dir})" if yolo_dir else ""))


if __name__ == "__main__":
    main()
