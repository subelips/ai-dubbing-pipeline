import ctypes
import json
import os
import re
import site
import subprocess
import sys
import urllib.request
import wave
from dataclasses import asdict, dataclass
from difflib import SequenceMatcher
from pathlib import Path
from typing import List, Optional, Tuple


# =====================================================================
# Khối tham số phiên chạy nhúng trực tiếp (tự động ghi đè khi đẩy phiên)
# =====================================================================
RUNTIME_PARAMS = {
    "pack_code": "pkg_default",
    "source_url": "",
    "capture_mode": "hybrid",
}


def ensure_cuda12_runtime_libs() -> bool:
    """Kiểm tra và nạp libcublas.so.12 / libcudnn.so.9 cho CTranslate2 (faster-whisper) trên Kaggle."""
    def _try_load_cublas12() -> bool:
        try:
            ctypes.CDLL("libcublas.so.12", mode=ctypes.RTLD_GLOBAL)
            return True
        except OSError:
            pass

        search_dirs: List[Path] = []
        for sp in site.getsitepackages() + [site.getusersitepackages()]:
            nv_root = Path(sp) / "nvidia"
            if nv_root.exists():
                search_dirs.extend([
                    nv_root / "cublas" / "lib",
                    nv_root / "cudnn" / "lib",
                    nv_root / "cuda_runtime" / "lib",
                ])

        loaded_cublas = False
        for d in search_dirs:
            if not d.exists():
                continue
            for so_name in ("libcudart.so.12", "libcublasLt.so.12", "libcublas.so.12", "libcudnn.so.9"):
                so_file = d / so_name
                if so_file.exists():
                    try:
                        ctypes.CDLL(str(so_file), mode=ctypes.RTLD_GLOBAL)
                        if so_name == "libcublas.so.12":
                            loaded_cublas = True
                    except OSError:
                        pass
        return loaded_cublas

    if _try_load_cublas12():
        return True

    print("[INFO] libcublas.so.12 chưa có sẵn; đang cài nvidia-cublas-cu12 & nvidia-cudnn-cu12...")
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", "nvidia-cublas-cu12", "nvidia-cudnn-cu12"],
        check=False,
    )
    ok = _try_load_cublas12()
    print(f"[INFO] Trạng thái nạp CUDA 12 runtime cho faster-whisper: {ok}")
    return ok


def ensure_dependencies() -> None:
    needed = []
    for mod_name, pkg_name in [
        ("numpy", "numpy"),
        ("cv2", "opencv-python-headless"),
        ("torch", "torch"),
        ("torchaudio", "torchaudio"),
        ("faster_whisper", "faster-whisper"),
        ("rapidocr_onnxruntime", "rapidocr-onnxruntime"),
        ("gdown", "gdown"),
        ("demucs", "demucs"),
        ("soundfile", "soundfile"),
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

import cv2
import gdown
import numpy as np
import soundfile as sf
import torch
from faster_whisper import WhisperModel


@dataclass
class SegmentItem:
    start: float
    end: float
    text: str
    source: str
    speaker: str = "SPEAKER_00"
    confidence: float = 0.0


def discover_param_files() -> List[Path]:
    roots = [
        Path("."),
        Path("/kaggle/src"),
        Path("/kaggle/working"),
        Path("/kaggle/input"),
    ]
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
    found_paths = discover_param_files()
    loaded_names: List[str] = []

    for p in found_paths:
        try:
            with open(p, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict):
                loaded_names.append(str(p))
                for k, v in data.items():
                    if v not in (None, ""):
                        merged[k] = v
        except Exception as exc:
            print(f"[WARN] Could not parse {p}: {exc}")

    if not merged.get("source_url"):
        for alt_key in ("video_url", "url", "media_url", "input_url"):
            val = merged.get(alt_key)
            if isinstance(val, str) and val.strip():
                merged["source_url"] = val.strip()
                break

    if not merged.get("source_url"):
        for env_key in ("SOURCE_URL", "VIDEO_URL", "MEDIA_URL"):
            env_val = os.environ.get(env_key, "").strip()
            if env_val:
                merged["source_url"] = env_val
                break

    print(f"[INFO] CWD={os.getcwd()} | Discovered param files: {loaded_names or ['none']}")
    print(f"[INFO] Runtime keys: {list(merged.keys())} | pack_code={merged.get('pack_code')} | has_source_url={bool(merged.get('source_url'))}")
    return merged


def extract_gdrive_file_id(url: str) -> Optional[str]:
    if "drive.google.com" not in url and "docs.google.com" not in url:
        return None
    patterns = [
        r"/file/d/([a-zA-Z0-9_-]+)",
        r"[?&]id=([a-zA-Z0-9_-]+)",
        r"/d/([a-zA-Z0-9_-]+)",
    ]
    for pat in patterns:
        m = re.search(pat, url)
        if m:
            return m.group(1)
    return None


def download_source_media(source_url: str, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    target_path = out_dir / "source_input.mp4"
    if not source_url:
        raise ValueError("Missing source_url in RUNTIME_PARAMS or runtime_params.json")

    if source_url.startswith("http://") or source_url.startswith("https://"):
        gdrive_id = extract_gdrive_file_id(source_url)
        if gdrive_id:
            print(f"[INFO] Detected Google Drive file id={gdrive_id}, downloading via gdown...")
            downloaded = gdown.download(id=gdrive_id, output=str(target_path), quiet=False, fuzzy=True)
            if not downloaded or not target_path.exists():
                raise RuntimeError(
                    f"gdown failed to download Google Drive file (id={gdrive_id}). Ensure file sharing is set to Anyone with the link."
                )
        else:
            req = urllib.request.Request(
                source_url,
                headers={"User-Agent": "Mozilla/5.0 MediaStudioClient/1.0"},
            )
            with urllib.request.urlopen(req, timeout=180) as resp:
                content_type = resp.headers.get("Content-Type", "unknown")
                final_url = resp.geturl()
                data = resp.read()
            target_path.write_bytes(data)
            print(f"[INFO] Content-Type={content_type} | FinalURL={final_url}")

        size_bytes = target_path.stat().st_size
        with open(target_path, "rb") as f:
            head_bytes = f.read(240)
        head_preview = head_bytes.decode("utf-8", errors="replace").strip().replace("\n", " ")
        print(f"[INFO] Downloaded media file: {size_bytes} bytes")
        if size_bytes < 1024 or head_preview.lower().startswith(("<!doctype", "<html")):
            raise RuntimeError(
                f"Downloaded file is not a valid video (size={size_bytes}B, preview={head_preview[:160]})"
            )
    else:
        local_path = Path(source_url)
        if not local_path.exists():
            raise FileNotFoundError(f"Source file not found: {source_url}")
        target_path.write_bytes(local_path.read_bytes())

    return target_path


def extract_audio_wav(video_path: Path, wav_path: Path, sample_rate: int = 44100) -> Path:
    wav_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(video_path),
        "-vn",
        "-acodec",
        "pcm_s16le",
        "-ar",
        str(sample_rate),
        "-ac",
        "2",
        str(wav_path),
    ]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if proc.returncode != 0:
        err_text = proc.stderr.decode("utf-8", errors="replace")[-2000:]
        print(f"[ERROR] ffmpeg failed (exit={proc.returncode}):\n{err_text}")
        raise RuntimeError(f"ffmpeg failed with exit code {proc.returncode}")
    return wav_path


def resample_wav_16k_mono(src_wav: Path, dst_wav: Path) -> Path:
    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(src_wav),
        "-vn",
        "-acodec",
        "pcm_s16le",
        "-ar",
        "16000",
        "-ac",
        "1",
        str(dst_wav),
    ]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if proc.returncode != 0:
        err_text = proc.stderr.decode("utf-8", errors="replace")[-2000:]
        print(f"[ERROR] ffmpeg resample failed:\n{err_text}")
        raise RuntimeError(f"ffmpeg resample failed with code {proc.returncode}")
    return dst_wav


def separate_vocals_with_demucs(stereo_wav: Path, work_dir: Path) -> Tuple[Path, Path]:
    model_name = os.environ.get("DEMUCS_MODEL", "htdemucs")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    demucs_out_root = work_dir / "demucs_separated"
    demucs_out_root.mkdir(parents=True, exist_ok=True)

    vocals_target = work_dir / "vocals_44k.wav"
    bg_target = work_dir / "accompaniment_44k.wav"

    cmd = [
        sys.executable,
        "-m",
        "demucs",
        "-n",
        model_name,
        "--two-stems",
        "vocals",
        "-d",
        device,
        "-o",
        str(demucs_out_root),
        str(stereo_wav),
    ]
    print(f"[INFO] Running Demucs ({model_name}) on {device}...")
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if proc.returncode != 0:
        err_text = proc.stderr.decode("utf-8", errors="replace")[-2000:]
        print(f"[WARN] Demucs CLI failed (exit={proc.returncode}):\n{err_text}\nFalling back to full mix WAV.")
        bg_target.write_bytes(stereo_wav.read_bytes())
        return stereo_wav, bg_target

    track_stem = stereo_wav.stem
    stem_dir = demucs_out_root / model_name / track_stem
    raw_vocals = stem_dir / "vocals.wav"
    raw_no_vocals = stem_dir / "no_vocals.wav"

    if raw_vocals.exists():
        vocals_target.write_bytes(raw_vocals.read_bytes())
    else:
        vocals_target = stereo_wav

    if raw_no_vocals.exists():
        bg_target.write_bytes(raw_no_vocals.read_bytes())
    else:
        bg_target.write_bytes(stereo_wav.read_bytes())

    print(f"[INFO] Demucs stems ready: vocals={vocals_target} | accompaniment={bg_target}")
    return vocals_target, bg_target


def load_pcm16_mono_wav(wav_path: Path) -> np.ndarray:
    with wave.open(str(wav_path), "rb") as wf:
        channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        framerate = wf.getframerate()
        n_frames = wf.getnframes()
        raw = wf.readframes(n_frames)
    if sampwidth != 2:
        data, sr = sf.read(str(wav_path), dtype="float32")
        if data.ndim > 1:
            data = data.mean(axis=1)
        print(f"[INFO] Loaded WAV via soundfile: rate={sr}Hz, duration={len(data)/max(sr,1):.2f}s")
        return data
    samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if channels > 1:
        samples = samples.reshape(-1, channels).mean(axis=1)
    print(f"[INFO] Loaded WAV directly via wave/numpy: rate={framerate}Hz, channels={channels}, duration={len(samples)/max(framerate,1):.2f}s")
    return samples


def transcribe_with_whisper(wav_path: Path, lang_hint: Optional[str] = None) -> List[SegmentItem]:
    has_cuda12 = torch.cuda.is_available() and ensure_cuda12_runtime_libs()
    device = "cuda" if has_cuda12 else "cpu"
    compute_type = "float16" if device == "cuda" else "int8"
    model_size = os.environ.get("WHISPER_MODEL", "large-v3" if device == "cuda" else "small")

    audio_array = load_pcm16_mono_wav(wav_path)
    try:
        model = WhisperModel(model_size, device=device, compute_type=compute_type)
        segments_iter, _ = model.transcribe(
            audio_array,
            language=lang_hint if lang_hint and lang_hint != "auto" else None,
            beam_size=5,
            vad_filter=True,
        )
        segments = list(segments_iter)
    except RuntimeError as exc:
        if device == "cuda" and ("libcublas" in str(exc) or "cudnn" in str(exc) or "CUDA" in str(exc)):
            print(f"[WARN] CUDA Whisper lỗi ({exc}); tự động chuyển sang CPU int8...")
            cpu_model_size = os.environ.get("WHISPER_CPU_MODEL", "small")
            model = WhisperModel(cpu_model_size, device="cpu", compute_type="int8")
            segments_iter, _ = model.transcribe(
                audio_array,
                language=lang_hint if lang_hint and lang_hint != "auto" else None,
                beam_size=5,
                vad_filter=True,
            )
            segments = list(segments_iter)
        else:
            raise

    results: List[SegmentItem] = []
    for seg in segments:
        cleaned = seg.text.strip()
        if cleaned:
            results.append(
                SegmentItem(
                    start=round(float(seg.start), 3),
                    end=round(float(seg.end), 3),
                    text=cleaned,
                    source="asr",
                    speaker="SPEAKER_00",
                    confidence=round(float(getattr(seg, "avg_logprob", 0.0)), 3),
                )
            )
    return results


def _box_metrics(box: List[List[float]], frame_w: int, frame_h: int) -> dict:
    xs = [pt[0] for pt in box]
    ys = [pt[1] for pt in box]
    x_min, x_max = min(xs), max(xs)
    y_min, y_max = min(ys), max(ys)
    cx = (x_min + x_max) / 2.0
    cy = (y_min + y_max) / 2.0
    box_w = max(1.0, x_max - x_min)
    box_h = max(1.0, y_max - y_min)
    return {
        "x_min": x_min,
        "x_max": x_max,
        "y_min": y_min,
        "y_max": y_max,
        "cx_norm": cx / max(1, frame_w),
        "cy_norm": cy / max(1, frame_h),
        "w_norm": box_w / max(1, frame_w),
        "h_norm": box_h / max(1, frame_h),
    }


def _is_likely_static_label(
    text: str,
    meta: dict,
    static_tracker: dict,
    ts: float,
) -> bool:
    """Phát hiện chữ tĩnh lặp lại tại cùng tọa độ (logo, watermark, tên kênh, tiêu đề cố định)."""
    norm_key = re.sub(r"\W+", "", text.lower())
    if not norm_key:
        return True

    if meta["h_norm"] < 0.018 and (meta["cy_norm"] < 0.12 or meta["cy_norm"] > 0.94):
        return True

    bucket = (
        norm_key[:24],
        round(meta["cx_norm"], 1),
        round(meta["cy_norm"], 1),
    )
    rec = static_tracker.get(bucket)
    if rec is None:
        static_tracker[bucket] = {"first_ts": ts, "last_ts": ts, "hits": 1}
        return False

    rec["last_ts"] = ts
    rec["hits"] += 1
    persisted_sec = rec["last_ts"] - rec["first_ts"]
    return rec["hits"] >= 3 and persisted_sec >= 4.0


def extract_ocr_lines(video_path: Path, sample_fps: float = 1.5) -> List[SegmentItem]:
    try:
        from rapidocr_onnxruntime import RapidOCR
    except ImportError:
        return []

    # RapidOCR dùng DBNet làm detector mặc định; gọi RapidOCR() không truyền kwargs cũ tránh KeyError model_path
    ocr = RapidOCR()
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return []

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    step_frames = max(1, int(round(fps / max(sample_fps, 0.2))))
    frame_idx = 0
    prev_text = ""
    static_tracker: dict = {}
    items: List[SegmentItem] = []

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if frame_idx % step_frames == 0:
            ts = round(frame_idx / fps, 3)
            h, w, _ = frame.shape
            # Đưa toàn bộ khung hình vào DBNet thay vì cắt cố định ROI
            ocr_out, _ = ocr(frame)
            if ocr_out:
                candidates = []
                for row in ocr_out:
                    if len(row) < 3:
                        continue
                    box, raw_txt, score = row[0], str(row[1]).strip(), float(row[2])
                    if not raw_txt or score < 0.55:
                        continue
                    meta = _box_metrics(box, w, h)
                    if _is_likely_static_label(raw_txt, meta, static_tracker, ts):
                        continue
                    if 0.08 <= meta["cx_norm"] <= 0.92:
                        candidates.append((meta["y_min"], meta["x_min"], raw_txt, score))

                if candidates:
                    candidates.sort(key=lambda c: (round(c[0] / max(1, h * 0.03)), c[1]))
                    merged = " ".join(c[2] for c in candidates).strip()
                    avg_conf = round(sum(c[3] for c in candidates) / len(candidates), 3)

                    if merged and SequenceMatcher(None, prev_text, merged).ratio() < 0.85:
                        items.append(
                            SegmentItem(
                                start=ts,
                                end=round(ts + (step_frames / fps), 3),
                                text=merged,
                                source="ocr",
                                speaker="SUBTITLE_OCR",
                                confidence=avg_conf,
                            )
                        )
                        prev_text = merged
        frame_idx += 1

    cap.release()
    cleaned_items: List[SegmentItem] = []
    static_prefixes = {
        k[0] for k, v in static_tracker.items()
        if v["hits"] >= 3 and (v["last_ts"] - v["first_ts"]) >= 4.0
    }
    for it in items:
        norm_it = re.sub(r"\W+", "", it.text.lower())[:24]
        if norm_it and norm_it in static_prefixes:
            continue
        cleaned_items.append(it)

    return cleaned_items


def merge_transcripts(asr_items: List[SegmentItem], ocr_items: List[SegmentItem], mode: str) -> List[SegmentItem]:
    if mode == "asr_only":
        return sorted(asr_items, key=lambda x: x.start)
    if mode == "ocr_only":
        return sorted(ocr_items, key=lambda x: x.start)

    combined = list(asr_items)
    for ocr_seg in ocr_items:
        overlaps = [
            a for a in asr_items
            if max(a.start, ocr_seg.start) <= min(a.end, ocr_seg.end) + 0.6
            and SequenceMatcher(None, a.text.lower(), ocr_seg.text.lower()).ratio() >= 0.65
        ]
        if not overlaps:
            combined.append(ocr_seg)

    return sorted(combined, key=lambda x: (x.start, x.end))


def format_srt_time(seconds: float) -> str:
    ms_total = max(0, int(round(seconds * 1000)))
    hours = ms_total // 3_600_000
    rem = ms_total % 3_600_000
    minutes = rem // 60_000
    rem = rem % 60_000
    secs = rem // 1000
    millis = rem % 1000
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"


def write_srt(items: List[SegmentItem], out_srt: Path) -> None:
    lines: List[str] = []
    for idx, item in enumerate(items, start=1):
        lines.append(str(idx))
        lines.append(f"{format_srt_time(item.start)} --> {format_srt_time(item.end)}")
        lines.append(re.sub(r"\s+", " ", item.text).strip())
        lines.append("")
    out_srt.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    params = load_runtime_params()
    pack_code = params.get("pack_code", "pkg_default")
    source_url = params.get("source_url", "")
    capture_mode = params.get("capture_mode", "hybrid")

    work_dir = Path("/kaggle/working") / pack_code
    work_dir.mkdir(parents=True, exist_ok=True)

    video_path = download_source_media(source_url, work_dir)
    stereo_wav = extract_audio_wav(video_path, work_dir / "full_44k.wav", sample_rate=44100)
    vocals_wav, bg_wav = separate_vocals_with_demucs(stereo_wav, work_dir)
    asr_wav = resample_wav_16k_mono(vocals_wav, work_dir / "audio_16k.wav")

    asr_items = [] if capture_mode == "ocr_only" else transcribe_with_whisper(asr_wav)
    ocr_items = [] if capture_mode == "asr_only" else extract_ocr_lines(video_path)

    final_items = merge_transcripts(asr_items, ocr_items, capture_mode)

    out_json = work_dir / "transcript.json"
    out_srt = work_dir / "transcript.srt"

    out_json.write_text(
        json.dumps(
            {
                "pack_code": pack_code,
                "capture_mode": capture_mode,
                "vocals_wav": str(vocals_wav),
                "accompaniment_wav": str(bg_wav),
                "segments": [asdict(x) for x in final_items],
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    write_srt(final_items, out_srt)
    print(f"Completed {pack_code}: {len(final_items)} segments -> {out_srt}")


if __name__ == "__main__":
    main()
