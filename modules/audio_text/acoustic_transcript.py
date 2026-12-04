import json
import os
import subprocess
import urllib.request
from dataclasses import asdict, dataclass
from difflib import SequenceMatcher
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import torch
from faster_whisper import WhisperModel
from pyannote.audio import Pipeline
from rapidocr_onnxruntime import RapidOCR


@dataclass
class CueItem:
    start: float
    end: float
    text: str
    speaker: str
    origin: str  # "ocr" | "asr" | "hybrid"


def load_runtime_params(param_path: Path) -> dict:
    if param_path.exists():
        return json.loads(param_path.read_text(encoding="utf-8"))
    return {
        "pack_code": os.getenv("PACK_CODE", "pkg_default"),
        "source_url": os.getenv("SOURCE_URL", ""),
        "capture_mode": os.getenv("CAPTURE_MODE", "hybrid"),
        "target_lang": os.getenv("TARGET_LANG", "vi"),
    }


def download_source_media(source_url: str, dest_path: Path) -> Path:
    if not source_url:
        raise ValueError("Missing source_url in runtime_params.json or environment.")
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(
        source_url,
        headers={"User-Agent": "Mozilla/5.0 (compatible; MediaTranscriptClient/1.0)"},
    )
    with urllib.request.urlopen(req, timeout=180) as resp, open(dest_path, "wb") as out_f:
        while True:
            chunk = resp.read(1024 * 1024)
            if not chunk:
                break
            out_f.write(chunk)
    return dest_path


def extract_mono_wav(video_path: Path, wav_path: Path, sample_rate: int = 16000) -> Path:
    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(video_path),
        "-vn",
        "-ac",
        "1",
        "-ar",
        str(sample_rate),
        "-c:a",
        "pcm_s16le",
        str(wav_path),
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return wav_path


def text_similarity(a: str, b: str) -> float:
    return SequenceMatcher(None, a.lower(), b.lower()).ratio()


def run_rapid_ocr(
    video_path: Path,
    sample_fps: float = 2.0,
    crop_top_ratio: float = 0.72,
    crop_bottom_ratio: float = 0.98,
    min_score: float = 0.65,
) -> list[CueItem]:
    ocr_engine = RapidOCR()
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video file: {video_path}")

    native_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    frame_step = max(1, int(round(native_fps / sample_fps)))

    cues: list[CueItem] = []
    active_text = ""
    start_ts = 0.0
    last_ts = 0.0
    frame_idx = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_idx % frame_step == 0:
            ts = frame_idx / native_fps
            h, w = frame.shape[:2]
            y1 = max(0, int(h * crop_top_ratio))
            y2 = min(h, int(h * crop_bottom_ratio))
            roi = frame[y1:y2, 0:w]

            result, _ = ocr_engine(roi)
            lines = []
            if result:
                for item in result:
                    # item format: [box, text, confidence]
                    txt = str(item[1]).strip()
                    conf = float(item[2])
                    if txt and conf >= min_score:
                        lines.append(txt)

            clean_text = " ".join(" ".join(lines).split()).strip()

            if not clean_text:
                if active_text:
                    cues.append(
                        CueItem(
                            start=round(start_ts, 3),
                            end=round(max(last_ts, start_ts + 0.4), 3),
                            text=active_text,
                            speaker="SPEAKER_00",
                            origin="ocr",
                        )
                    )
                    active_text = ""
            else:
                if active_text and text_similarity(clean_text, active_text) >= 0.85:
                    last_ts = ts
                    if len(clean_text) > len(active_text):
                        active_text = clean_text
                else:
                    if active_text:
                        cues.append(
                            CueItem(
                                start=round(start_ts, 3),
                                end=round(max(last_ts, start_ts + 0.4), 3),
                                text=active_text,
                                speaker="SPEAKER_00",
                                origin="ocr",
                            )
                        )
                    active_text = clean_text
                    start_ts = ts
                    last_ts = ts

        frame_idx += 1

    cap.release()

    if active_text:
        cues.append(
            CueItem(
                start=round(start_ts, 3),
                end=round(last_ts + 0.5, 3),
                text=active_text,
                speaker="SPEAKER_00",
                origin="ocr",
            )
        )

    return cues


def run_whisper_asr(
    wav_path: Path,
    model_size: str = "large-v3",
    language: Optional[str] = None,
) -> list[CueItem]:
    use_cuda = torch.cuda.is_available()
    device = "cuda" if use_cuda else "cpu"
    compute_type = "float16" if use_cuda else "int8"

    model = WhisperModel(model_size, device=device, compute_type=compute_type)
    segments, _ = model.transcribe(
        str(wav_path),
        language=language,
        vad_filter=True,
        vad_parameters={"min_silence_duration_ms": 350},
        beam_size=5,
    )

    cues: list[CueItem] = []
    for seg in segments:
        txt = " ".join(seg.text.split()).strip()
        if txt:
            cues.append(
                CueItem(
                    start=round(float(seg.start), 3),
                    end=round(float(seg.end), 3),
                    text=txt,
                    speaker="SPEAKER_00",
                    origin="asr",
                )
            )
    return cues


def run_pyannote_diarization(wav_path: Path, hf_token: str) -> list[tuple[float, float, str]]:
    if not hf_token:
        return []

    pipeline = Pipeline.from_pretrained(
        "pyannote/speaker-diarization-3.1",
        use_auth_token=hf_token,
    )
    if torch.cuda.is_available():
        pipeline.to(torch.device("cuda"))

    diarization = pipeline(str(wav_path))
    turns: list[tuple[float, float, str]] = []
    for turn, _, speaker in diarization.itertracks(yield_label=True):
        turns.append((float(turn.start), float(turn.end), str(speaker)))
    return turns


def assign_speakers(cues: list[CueItem], speaker_turns: list[tuple[float, float, str]]) -> list[CueItem]:
    if not speaker_turns:
        return cues

    for cue in cues:
        best_speaker = cue.speaker
        best_overlap = 0.0
        for t_start, t_end, spk in speaker_turns:
            overlap = max(0.0, min(cue.end, t_end) - max(cue.start, t_start))
            if overlap > best_overlap:
                best_overlap = overlap
                best_speaker = spk
        cue.speaker = best_speaker
    return cues


def merge_ocr_and_asr(
    ocr_cues: list[CueItem],
    asr_cues: list[CueItem],
    overlap_threshold: float = 0.35,
) -> list[CueItem]:
    if not ocr_cues:
        return list(asr_cues)
    if not asr_cues:
        return list(ocr_cues)

    merged: list[CueItem] = list(ocr_cues)

    for a_cue in asr_cues:
        a_dur = max(1e-6, a_cue.end - a_cue.start)
        matched = False
        for o_cue in merged:
            overlap = max(0.0, min(a_cue.end, o_cue.end) - max(a_cue.start, o_cue.start))
            if (overlap / a_dur) >= overlap_threshold:
                matched = True
                if o_cue.origin == "ocr":
                    o_cue.origin = "hybrid"
                break
        if not matched:
            merged.append(a_cue)

    merged.sort(key=lambda item: (item.start, item.end))
    return merged


def format_srt_time(seconds: float) -> str:
    ms = max(0, int(round(seconds * 1000)))
    hours, rem = divmod(ms, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    secs, millis = divmod(rem, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"


def export_srt(cues: list[CueItem], srt_path: Path, include_speaker: bool = True) -> None:
    blocks: list[str] = []
    for idx, cue in enumerate(cues, start=1):
        line_text = f"[{cue.speaker}] {cue.text}" if include_speaker and cue.speaker else cue.text
        blocks.append(str(idx))
        blocks.append(f"{format_srt_time(cue.start)} --> {format_srt_time(cue.end)}")
        blocks.append(line_text)
        blocks.append("")
    srt_path.write_text("\n".join(blocks), encoding="utf-8")


def main() -> None:
    base_dir = Path(__file__).resolve().parent
    work_dir = Path("/kaggle/working")
    out_dir = work_dir / "transcript_bundle"
    out_dir.mkdir(parents=True, exist_ok=True)

    params = load_runtime_params(base_dir / "runtime_params.json")
    pack_code = params.get("pack_code", "pkg_default")
    source_url = params.get("source_url", "")
    capture_mode = params.get("capture_mode", "hybrid")
    hf_token = os.getenv("HF_TOKEN", "").strip()
    whisper_size = os.getenv("WHISPER_MODEL", "large-v3")
    source_lang = os.getenv("SOURCE_LANG", "").strip() or None

    raw_video = work_dir / f"{pack_code}_source.mp4"
    mono_wav = work_dir / f"{pack_code}_16k.wav"

    download_source_media(source_url, raw_video)
    extract_mono_wav(raw_video, mono_wav)

    ocr_cues: list[CueItem] = []
    asr_cues: list[CueItem] = []

    if capture_mode in ("hybrid", "ocr_only"):
        ocr_cues = run_rapid_ocr(raw_video)

    if capture_mode in ("hybrid", "asr_only"):
        asr_cues = run_whisper_asr(mono_wav, model_size=whisper_size, language=source_lang)

    if capture_mode == "ocr_only":
        cues = ocr_cues
    elif capture_mode == "asr_only":
        cues = asr_cues
    else:
        cues = merge_ocr_and_asr(ocr_cues, asr_cues)

    speaker_turns = run_pyannote_diarization(mono_wav, hf_token)
    cues = assign_speakers(cues, speaker_turns)

    srt_file = out_dir / f"{pack_code}.srt"
    json_file = out_dir / f"{pack_code}_transcript.json"

    export_srt(cues, srt_file, include_speaker=bool(speaker_turns))
    json_file.write_text(
        json.dumps(
            {
                "pack_code": pack_code,
                "capture_mode": capture_mode,
                "speaker_diarization": bool(speaker_turns),
                "total_cues": len(cues),
                "cues": [asdict(c) for c in cues],
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Finished transcript for {pack_code}: {len(cues)} cues exported.")


if __name__ == "__main__":
    main()
