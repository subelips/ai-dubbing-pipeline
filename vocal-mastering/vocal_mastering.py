import json
import os
import subprocess
import sys
from pathlib import Path
from typing import List, Optional

import numpy as np
import soundfile as sf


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


VOICE_STYLE_MAP = {
    "cinematic": "Ngọc Linh",
    "storytelling": "Ngọc Linh",
    "news": "Mai Anh",
    "natural": "Minh Quân",
    "warm": "Quỳnh Anh",
    "dramatic": "Thái Sơn",
}


def ensure_dependencies() -> None:
    needed = []
    for mod_name, pkg_name in [
        ("numpy", "numpy"),
        ("soundfile", "soundfile"),
        ("vieneu", "vieneu"),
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

from vieneu import Vieneu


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
    print(f"[INFO] Mastering params: pack_code={merged.get('pack_code')} | voice_style={merged.get('voice_style')}")
    return merged


def find_adapted_segments(pack_code: str) -> List[dict]:
    candidates = [
        Path("/kaggle/working") / pack_code / "adapted_transcript.json",
        Path("input_pack") / pack_code / "adapted_transcript.json",
    ]
    for c in candidates:
        if c.exists():
            payload = json.loads(c.read_text(encoding="utf-8"))
            if payload.get("segments"):
                return payload["segments"]

    for root in [Path("/kaggle/working"), Path("input_pack"), Path("/kaggle/input"), Path(".")]:
        if root.exists():
            for p in root.rglob("adapted_transcript.json"):
                payload = json.loads(p.read_text(encoding="utf-8"))
                if payload.get("segments"):
                    return payload["segments"]

    raise FileNotFoundError("Không tìm thấy dữ liệu thoại đã chuyển ngữ (adapted_transcript.json)")


def find_accompaniment_wav(pack_code: str) -> Optional[Path]:
    candidates = [
        Path("/kaggle/working") / pack_code / "accompaniment_44k.wav",
        Path("input_pack") / pack_code / "accompaniment_44k.wav",
    ]
    for c in candidates:
        if c.exists():
            return c
    for root in [Path("/kaggle/working"), Path("input_pack"), Path("/kaggle/input")]:
        if root.exists():
            for p in root.rglob("accompaniment_44k.wav"):
                return p
    return None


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


def init_vieneu_tts() -> Vieneu:
    model_repo = os.environ.get("VIENEU_MODEL", "pnnbao-ump/VieNeu-TTS-v3-Turbo")
    print(f"[INFO] Initializing VieNeu-TTS ({model_repo})...")
    tts = Vieneu(model_repo=model_repo)
    return tts


def resolve_voice(tts: Vieneu, voice_style: str) -> str:
    custom_voice = os.environ.get("VIENEU_VOICE", "").strip()
    if custom_voice:
        return custom_voice
    mapped = VOICE_STYLE_MAP.get(voice_style.lower(), "Ngọc Linh")
    try:
        presets = tts.list_preset_voices()
        if isinstance(presets, (list, tuple)) and presets:
            if mapped in presets:
                return mapped
            for cand in ("Ngọc Linh", "Minh Quân", "Mai Anh", presets[0]):
                if cand in presets:
                    return cand
    except Exception:
        pass
    return mapped


def fit_or_pad_segment_audio(audio: np.ndarray, sr: int, target_dur: float) -> np.ndarray:
    target_samples = max(1, int(round(target_dur * sr)))
    cur_len = len(audio)
    if cur_len == target_samples:
        return audio.astype(np.float32)
    if cur_len < target_samples:
        pad = np.zeros(target_samples - cur_len, dtype=np.float32)
        return np.concatenate([audio.astype(np.float32), pad])

    ratio = cur_len / target_samples
    if 1.0 < ratio <= 1.35:
        tmp_in = Path("/tmp/vieneu_seg_in.wav")
        tmp_out = Path("/tmp/vieneu_seg_out.wav")
        sf.write(str(tmp_in), audio, sr)
        cmd = [
            "ffmpeg", "-y", "-i", str(tmp_in),
            "-filter:a", f"atempo={ratio:.3f}",
            str(tmp_out),
        ]
        res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        if res.returncode == 0 and tmp_out.exists():
            stretched, _ = sf.read(str(tmp_out), dtype="float32")
            if stretched.ndim > 1:
                stretched = stretched.mean(axis=1)
            if len(stretched) < target_samples:
                stretched = np.concatenate([stretched, np.zeros(target_samples - len(stretched), dtype=np.float32)])
            return stretched[:target_samples].astype(np.float32)

    return audio[:target_samples].astype(np.float32)


def mix_with_accompaniment(vocal_track: np.ndarray, sr: int, bg_wav: Optional[Path]) -> np.ndarray:
    if not bg_wav or not bg_wav.exists():
        peak = np.max(np.abs(vocal_track)) if len(vocal_track) else 0.0
        if peak > 1.0:
            vocal_track = vocal_track / peak * 0.95
        return vocal_track

    bg_data, bg_sr = sf.read(str(bg_wav), dtype="float32")
    if bg_data.ndim > 1:
        bg_data = bg_data.mean(axis=1)

    if bg_sr != sr:
        tmp_bg_in = Path("/tmp/bg_raw.wav")
        tmp_bg_out = Path("/tmp/bg_resamp.wav")
        sf.write(str(tmp_bg_in), bg_data, bg_sr)
        subprocess.run(
            ["ffmpeg", "-y", "-i", str(tmp_bg_in), "-ar", str(sr), "-ac", "1", str(tmp_bg_out)],
            check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        )
        bg_data, _ = sf.read(str(tmp_bg_out), dtype="float32")
        if bg_data.ndim > 1:
            bg_data = bg_data.mean(axis=1)

    total_len = max(len(vocal_track), len(bg_data))
    v_pad = np.zeros(total_len, dtype=np.float32)
    b_pad = np.zeros(total_len, dtype=np.float32)
    v_pad[:len(vocal_track)] = vocal_track
    b_pad[:len(bg_data)] = bg_data * 0.35

    mixed = v_pad + b_pad
    peak = np.max(np.abs(mixed)) if len(mixed) else 0.0
    if peak > 0.98:
        mixed = mixed / peak * 0.98
    return mixed.astype(np.float32)


def mux_video_with_audio(video_path: Optional[Path], wav_path: Path, out_mp4: Path) -> Optional[Path]:
    if not video_path or not video_path.exists():
        return None
    cmd = [
        "ffmpeg", "-y",
        "-i", str(video_path),
        "-i", str(wav_path),
        "-map", "0:v:0",
        "-map", "1:a:0",
        "-c:v", "copy",
        "-c:a", "aac",
        "-b:a", "192k",
        "-shortest",
        str(out_mp4),
    ]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if proc.returncode == 0 and out_mp4.exists():
        return out_mp4
    return None


def main() -> None:
    params = load_runtime_params()
    pack_code = params.get("pack_code", "pkg_default")
    voice_style = params.get("voice_style", "cinematic")

    work_dir = Path("/kaggle/working") / pack_code
    work_dir.mkdir(parents=True, exist_ok=True)

    segments = find_adapted_segments(pack_code)
    tts = init_vieneu_tts()
    voice_name = resolve_voice(tts, voice_style)
    print(f"[INFO] Using VieNeu voice={voice_name} for style={voice_style}")

    sr = 48000
    max_end = max([float(s.get("end", 0.0)) for s in segments] + [1.0])
    vocal_track = np.zeros(int(np.ceil(max_end * sr)) + sr, dtype=np.float32)

    for seg in segments:
        txt = str(seg.get("adapted_text") or seg.get("text") or "").strip()
        if not txt:
            continue
        start = max(0.0, float(seg.get("start", 0.0)))
        end = max(start + 0.5, float(seg.get("end", start + 1.0)))
        dur = end - start

        audio = tts.infer(txt, voice=voice_name, temperature=0.8)
        audio_np = np.asarray(audio, dtype=np.float32)
        if audio_np.ndim > 1:
            audio_np = audio_np.mean(axis=1)

        fitted = fit_or_pad_segment_audio(audio_np, sr, dur)
        s_idx = int(round(start * sr))
        e_idx = s_idx + len(fitted)
        if e_idx > len(vocal_track):
            vocal_track = np.pad(vocal_track, (0, e_idx - len(vocal_track)), mode="constant")
        vocal_track[s_idx:e_idx] += fitted

    bg_wav = find_accompaniment_wav(pack_code)
    final_mix = mix_with_accompaniment(vocal_track, sr, bg_wav)

    out_wav = work_dir / "dubbed_audio_48k.wav"
    sf.write(str(out_wav), final_mix, sr)

    src_video = find_source_video(pack_code)
    out_mp4 = mux_video_with_audio(src_video, out_wav, work_dir / "dubbed_output.mp4")

    print(f"Completed mastering for {pack_code}: audio -> {out_wav}" + (f" | video -> {out_mp4}" if out_mp4 else ""))


if __name__ == "__main__":
    main()
