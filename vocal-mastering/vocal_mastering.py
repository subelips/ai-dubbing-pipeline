import json
import os
import subprocess
import sys
from pathlib import Path
from typing import List, Optional, Tuple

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
    print(f"[INFO] Mastering params: pack_code={merged.get('pack_code')} | target_lang={merged.get('target_lang', 'vi')}")
    return merged


def find_file_candidates(pack_code: str, filenames: List[str]) -> Optional[Path]:
    search_roots = [
        Path("/kaggle/working") / pack_code,
        Path("input_pack") / pack_code,
        Path("/kaggle/working"),
        Path("input_pack"),
        Path("/kaggle/input"),
        Path("."),
    ]
    for root in search_roots:
        if not root.exists():
            continue
        for fname in filenames:
            direct = root / fname
            if direct.exists():
                return direct
    for root in [Path("/kaggle/working"), Path("input_pack"), Path("/kaggle/input")]:
        if root.exists():
            for fname in filenames:
                for p in root.rglob(fname):
                    return p
    return None


def find_adapted_segments(pack_code: str) -> List[dict]:
    path = find_file_candidates(pack_code, ["adapted_transcript.json"])
    if path and path.exists():
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload.get("segments"):
            return payload["segments"]
    raise FileNotFoundError("Không tìm thấy dữ liệu thoại đã chuyển ngữ (adapted_transcript.json)")


def find_raw_transcript_segments(pack_code: str) -> List[dict]:
    path = find_file_candidates(pack_code, ["transcript.json"])
    if path and path.exists():
        payload = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(payload.get("segments"), list):
            return payload["segments"]
    return []


def find_source_audio_for_ref(pack_code: str, work_dir: Path) -> Optional[Path]:
    # Ưu tiên giọng tách riêng từ Demucs (vocals_44k.wav), sau đó tới audio_16k.wav hoặc trích trực tiếp từ source_input.mp4
    existing = find_file_candidates(pack_code, ["vocals_44k.wav", "audio_16k.wav", "full_44k.wav"])
    if existing and existing.exists():
        return existing

    video_path = find_file_candidates(pack_code, ["source_input.mp4"])
    if video_path and video_path.exists():
        extracted_wav = work_dir / "ref_source_full.wav"
        cmd = [
            "ffmpeg", "-y", "-i", str(video_path),
            "-vn", "-acodec", "pcm_s16le", "-ar", "24000", "-ac", "1",
            str(extracted_wav),
        ]
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        if proc.returncode == 0 and extracted_wav.exists():
            return extracted_wav
    return None


def find_accompaniment_wav(pack_code: str) -> Optional[Path]:
    return find_file_candidates(pack_code, ["accompaniment_44k.wav"])


def find_source_video(pack_code: str) -> Optional[Path]:
    return find_file_candidates(pack_code, ["source_input.mp4"])


def build_actor_reference(
    pack_code: str,
    adapted_segments: List[dict],
    work_dir: Path,
) -> Tuple[Optional[Path], str]:
    """
    Trích đoạn âm thanh mẫu giọng diễn viên từ video nguồn (ưu tiên vocals_44k.wav)
    kèm lời thoại gốc tương ứng để clone giọng qua VieNeu-TTS.
    """
    src_audio = find_source_audio_for_ref(pack_code, work_dir)
    if not src_audio or not src_audio.exists():
        print("[WARN] Không tìm thấy audio nguồn để trích mẫu clone giọng diễn viên.")
        return None, ""

    raw_segs = find_raw_transcript_segments(pack_code)
    candidate_pool = raw_segs if raw_segs else adapted_segments

    best_seg = None
    best_score = -1.0
    for seg in candidate_pool:
        txt = str(seg.get("source_text") or seg.get("text") or "").strip()
        start = float(seg.get("start", 0.0))
        end = float(seg.get("end", start))
        dur = end - start
        if not txt or dur < 1.5:
            continue
        # Ưu tiên đoạn dài khoảng 3s - 10s, câu rõ ràng không quá ngắn
        dur_score = 10.0 - abs(dur - 5.5)
        len_score = min(len(txt), 120) * 0.05
        score = dur_score + len_score
        if score > best_score:
            best_score = score
            best_seg = (start, end, txt)

    if best_seg is None:
        # Fallback lấy 6 giây đầu của audio nguồn nếu không có segment phù hợp
        ref_wav = work_dir / "actor_ref.wav"
        cmd = [
            "ffmpeg", "-y", "-i", str(src_audio),
            "-ss", "0", "-t", "6.0",
            "-acodec", "pcm_s16le", "-ar", "24000", "-ac", "1",
            str(ref_wav),
        ]
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        if proc.returncode == 0 and ref_wav.exists():
            fallback_txt = str(
                adapted_segments[0].get("source_text")
                or adapted_segments[0].get("text")
                or ""
            ).strip() if adapted_segments else ""
            print(f"[INFO] Trích mẫu giọng dự phòng 6s đầu tại {ref_wav}")
            return ref_wav, fallback_txt
        return None, ""

    start_ts, end_ts, ref_text = best_seg
    # Giới hạn tối đa 10 giây để clone gọn và ổn định
    clip_dur = min(10.0, max(1.5, end_ts - start_ts))
    ref_wav = work_dir / "actor_ref.wav"
    cmd = [
        "ffmpeg", "-y",
        "-ss", f"{start_ts:.3f}",
        "-t", f"{clip_dur:.3f}",
        "-i", str(src_audio),
        "-acodec", "pcm_s16le", "-ar", "24000", "-ac", "1",
        str(ref_wav),
    ]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if proc.returncode != 0 or not ref_wav.exists():
        print("[WARN] Cắt đoạn mẫu giọng diễn viên thất bại.")
        return None, ""

    print(f"[INFO] Đã trích mẫu giọng diễn viên ({clip_dur:.2f}s từ {start_ts:.2f}s): {ref_wav} | ref_text={ref_text!r}")
    return ref_wav, ref_text


def init_vieneu_tts() -> Vieneu:
    model_repo = os.environ.get("VIENEU_MODEL", "pnnbao-ump/VieNeu-TTS-v3-Turbo")
    print(f"[INFO] Initializing VieNeu-TTS ({model_repo})...")
    return Vieneu(model_repo=model_repo)


def synthesize_cloned_segment(
    tts: Vieneu,
    text: str,
    ref_audio: Optional[Path],
    ref_text: str,
    target_lang: str = "vi",
) -> np.ndarray:
    """Clone giọng diễn viên từ ref_audio + ref_text nếu có; thử các chữ ký phương thức phổ biến của Vieneu."""
    if ref_audio and ref_audio.exists():
        if hasattr(tts, "clone_voice") and callable(getattr(tts, "clone_voice")):
            try:
                voice_data = tts.clone_voice(ref_audio=str(ref_audio), ref_text=ref_text)
                audio = tts.infer(text, voice=voice_data, temperature=0.8)
                return np.asarray(audio, dtype=np.float32)
            except TypeError:
                pass
            except Exception as exc:
                print(f"[WARN] clone_voice gặp lỗi, thử truyền trực tiếp vào infer: {exc}")

        for kwargs in (
            {"ref_audio": str(ref_audio), "ref_text": ref_text, "temperature": 0.8},
            {"ref_audio_path": str(ref_audio), "ref_text": ref_text, "temperature": 0.8},
            {"audio_prompt": str(ref_audio), "prompt_text": ref_text, "temperature": 0.8},
        ):
            try:
                audio = tts.infer(text, **kwargs)
                return np.asarray(audio, dtype=np.float32)
            except TypeError:
                continue
            except Exception as exc:
                print(f"[WARN] infer với tham số clone {list(kwargs.keys())} lỗi: {exc}")
                break

    audio = tts.infer(text, temperature=0.8)
    return np.asarray(audio, dtype=np.float32)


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
    target_lang = params.get("target_lang", "vi")

    work_dir = Path("/kaggle/working") / pack_code
    work_dir.mkdir(parents=True, exist_ok=True)

    segments = find_adapted_segments(pack_code)
    ref_audio, ref_text = build_actor_reference(pack_code, segments, work_dir)
    tts = init_vieneu_tts()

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

        audio_np = synthesize_cloned_segment(tts, txt, ref_audio, ref_text, target_lang=target_lang)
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
