import json
import os
import re
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import List, Optional

import cv2
from PIL import Image


# =====================================================================
# Khối tham số phiên chạy nhúng trực tiếp (tự động ghi đè khi đẩy phiên)
# =====================================================================
RUNTIME_PARAMS = {
    "pack_code": "pkg_default",
    "source_url": "",
    "capture_mode": "hybrid",
    "target_lang": "vi",
    "voice_style": "cinematic",
}


def ensure_dependencies() -> None:
    needed = []
    for mod_name, pkg_name in [
        ("torch", "torch"),
        ("transformers", "transformers"),
        ("accelerate", "accelerate"),
        ("PIL", "Pillow"),
        ("cv2", "opencv-python-headless"),
    ]:
        try:
            __import__(mod_name)
        except ImportError:
            needed.append(pkg_name)
    if needed:
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "-q", *needed],
            check=True,
        )


ensure_dependencies()

import torch
from transformers import AutoModelForImageTextToText, AutoProcessor


@dataclass
class AdaptedSegment:
    index: int
    start: float
    end: float
    source_text: str
    adapted_text: str
    speaker: str = "SPEAKER_00"
    source: str = "hybrid"
    max_chars_hint: int = 80


def discover_param_files() -> List[Path]:
    roots = [Path("."), Path("/kaggle/src"), Path("/kaggle/working"), Path("/kaggle/input")]
    found: List[Path] = []
    seen = set()
    for root in roots:
        if not root.exists():
            continue
        direct = root / "runtime_params.json"
        if direct.exists() and direct.resolve() not in seen:
            seen.add(direct.resolve())
            found.append(direct)
        try:
            for p in root.rglob("*.json"):
                if p.name == "runtime_params.json" or "runtime_params" in p.name:
                    res = p.resolve()
                    if res not in seen:
                        seen.add(res)
                        found.append(p)
        except Exception:
            pass
    return found


def load_runtime_params() -> dict:
    merged = dict(RUNTIME_PARAMS)
    for p in discover_param_files():
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                for k, v in data.items():
                    if v not in (None, ""):
                        merged[k] = v
        except Exception as exc:
            print(f"[WARN] Could not parse {p}: {exc}")
    print(f"[INFO] Adaptation params: pack_code={merged.get('pack_code')} | target_lang={merged.get('target_lang')} | voice_style={merged.get('voice_style')}")
    return merged


def find_transcript_json(pack_code: str) -> Path:
    candidates = [
        Path("/kaggle/working") / pack_code / "transcript.json",
        Path("input_pack") / pack_code / "transcript.json",
    ]
    for c in candidates:
        if c.exists():
            return c
    for root in [Path("/kaggle/working"), Path("input_pack"), Path("/kaggle/input"), Path(".")]:
        if root.exists():
            for p in root.rglob("transcript.json"):
                return p
    raise FileNotFoundError("Không tìm thấy tệp transcript.json từ bước acoustic-transcript")


def find_source_video(pack_code: str) -> Optional[Path]:
    candidates = [
        Path("/kaggle/working") / pack_code / "source_input.mp4",
        Path("input_pack") / pack_code / "source_input.mp4",
    ]
    for c in candidates:
        if c.exists():
            return c
    for root in [Path("/kaggle/working"), Path("input_pack"), Path("/kaggle/input")]:
        if root.exists():
            for p in root.rglob("source_input.mp4"):
                return p
    return None


def sample_frame_at_time(video_path: Optional[Path], ts: float, out_dir: Path) -> Optional[Image.Image]:
    if not video_path or not video_path.exists():
        return None
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return None
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    frame_no = max(0, int(round(ts * fps)))
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_no)
    ret, frame = cap.read()
    cap.release()
    if not ret or frame is None:
        return None
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    img = Image.fromarray(rgb)
    img.thumbnail((640, 640))
    return img


def parse_srt_time(ts_str: str) -> float:
    m = re.match(r"(\d{2}):(\d{2}):(\d{2}),(\d{3})", ts_str.strip())
    if not m:
        return 0.0
    h, mi, s, ms = map(int, m.groups())
    return h * 3600 + mi * 60 + s + ms / 1000.0


def load_segments_from_srt(srt_path: Path) -> List[dict]:
    content = srt_path.read_text(encoding="utf-8")
    blocks = re.split(r"\n\s*\n", content.strip())
    segs = []
    for idx, blk in enumerate(blocks, start=1):
        lines = [ln.strip() for ln in blk.splitlines() if ln.strip()]
        if len(lines) >= 2 and "-->" in lines[1]:
            parts = lines[1].split("-->")
            start = parse_srt_time(parts[0])
            end = parse_srt_time(parts[1])
            text = " ".join(lines[2:]) if len(lines) > 2 else ""
            segs.append({
                "index": idx,
                "start": start,
                "end": end,
                "text": text,
                "speaker": "SPEAKER_00",
                "source": "srt",
            })
    return segs


def load_qwen3_vl_model():
    model_id = os.environ.get("QWEN3_VL_MODEL", "Qwen/Qwen3-VL-4B-Instruct")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if (device == "cuda" and torch.cuda.is_bf16_supported()) else (torch.float16 if device == "cuda" else torch.float32)

    print(f"[INFO] Loading {model_id} on {device} ({dtype})...")
    processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
    model = AutoModelForImageTextToText.from_pretrained(
        model_id,
        torch_dtype=dtype,
        device_map="auto" if device == "cuda" else None,
        trust_remote_code=True,
    )
    if device != "cuda":
        model = model.to(device)
    model.eval()
    return model, processor


def adapt_segment_with_qwen(
    model,
    processor,
    text: str,
    start: float,
    end: float,
    target_lang: str,
    voice_style: str,
    frame_img: Optional[Image.Image] = None,
) -> str:
    duration = max(0.5, end - start)
    max_chars_hint = max(16, int(round(duration * 16)))

    system_prompt = (
        "Bạn là biên dịch viên điện ảnh và lồng tiếng chuyên nghiệp. "
        "Hãy chuyển ngữ lời thoại sao cho tự nhiên, giàu sắc thái nhân vật, đúng ngữ cảnh hình ảnh, "
        "súc tích vừa nhịp đọc trong khoảng thời gian cho phép. Chỉ trả về đúng câu thoại đã dịch, không giải thích thêm."
    )
    user_instruction = (
        f"Ngôn ngữ đích: {target_lang} | Phong cách giọng: {voice_style} | "
        f"Thời lượng: {duration:.2f}s (gợi ý tối đa ~{max_chars_hint} ký tự).\n"
        f"Thoại gốc: {text}"
    )

    content = []
    if frame_img is not None:
        content.append({"type": "image", "image": frame_img})
    content.append({"type": "text", "text": user_instruction})

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": content},
    ]

    prompt_text = processor.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )

    if frame_img is not None:
        inputs = processor(
            text=[prompt_text],
            images=[frame_img],
            padding=True,
            return_tensors="pt",
        )
    else:
        inputs = processor(
            text=[prompt_text],
            padding=True,
            return_tensors="pt",
        )

    inputs = {k: v.to(model.device) if hasattr(v, "to") else v for k, v in inputs.items()}

    with torch.inference_mode():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=256,
            do_sample=True,
            temperature=0.6,
            top_p=0.85,
        )

    trimmed_ids = [
        out_ids[len(in_ids):]
        for in_ids, out_ids in zip(inputs["input_ids"], output_ids)
    ]
    translated = processor.batch_decode(
        trimmed_ids,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )[0].strip()

    translated = translated.strip('"' + chr(0x201c) + chr(0x201d))
    return translated or text


def format_srt_time(seconds: float) -> str:
    ms_total = max(0, int(round(seconds * 1000)))
    hours = ms_total // 3_600_000
    rem = ms_total % 3_600_000
    minutes = rem // 60_000
    rem = rem % 60_000
    secs = rem // 1000
    millis = rem % 1000
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"


def write_adapted_srt(items: List[AdaptedSegment], out_srt: Path) -> None:
    lines: List[str] = []
    for item in items:
        lines.append(str(item.index))
        lines.append(f"{format_srt_time(item.start)} --> {format_srt_time(item.end)}")
        lines.append(re.sub(r"\s+", " ", item.adapted_text).strip())
        lines.append("")
    out_srt.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    params = load_runtime_params()
    pack_code = params.get("pack_code", "pkg_default")
    target_lang = params.get("target_lang", "vi")
    voice_style = params.get("voice_style", "cinematic")

    work_dir = Path("/kaggle/working") / pack_code
    work_dir.mkdir(parents=True, exist_ok=True)

    json_path = find_transcript_json(pack_code)
    raw_payload = json.loads(json_path.read_text(encoding="utf-8"))
    raw_segments = raw_payload.get("segments", [])
    if not raw_segments:
        srt_fallback = json_path.with_suffix(".srt")
        if srt_fallback.exists():
            raw_segments = load_segments_from_srt(srt_fallback)

    video_path = find_source_video(pack_code)
    model, processor = load_qwen3_vl_model()

    adapted_items: List[AdaptedSegment] = []
    for idx, seg in enumerate(raw_segments, start=1):
        start = float(seg.get("start", 0.0))
        end = float(seg.get("end", start + 1.0))
        src_text = str(seg.get("text", "")).strip()
        if not src_text:
            continue
        mid_ts = (start + end) / 2.0
        frame_img = sample_frame_at_time(video_path, mid_ts, work_dir)
        adapted_txt = adapt_segment_with_qwen(
            model=model,
            processor=processor,
            text=src_text,
            start=start,
            end=end,
            target_lang=target_lang,
            voice_style=voice_style,
            frame_img=frame_img,
        )
        duration = max(0.5, end - start)
        adapted_items.append(
            AdaptedSegment(
                index=idx,
                start=start,
                end=end,
                source_text=src_text,
                adapted_text=adapted_txt,
                speaker=str(seg.get("speaker", "SPEAKER_00")),
                source=str(seg.get("source", "hybrid")),
                max_chars_hint=max(16, int(round(duration * 16))),
            )
        )

    out_json = work_dir / "adapted_transcript.json"
    out_srt = work_dir / "adapted_subtitles.srt"

    out_json.write_text(
        json.dumps(
            {
                "pack_code": pack_code,
                "target_lang": target_lang,
                "voice_style": voice_style,
                "segments": [asdict(x) for x in adapted_items],
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    write_adapted_srt(adapted_items, out_srt)
    print(f"Completed adaptation for {pack_code}: {len(adapted_items)} segments -> {out_srt}")


if __name__ == "__main__":
    main()
