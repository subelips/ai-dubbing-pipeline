import json
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Cue:
    start: float
    end: float
    text: str
    origin: str  # "ocr" | "asr"


def format_srt_timestamp(seconds: float) -> str:
    ms = max(0, int(round(seconds * 1000)))
    hours, rem = divmod(ms, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    secs, millis = divmod(rem, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"


def collect_ocr_cues(sampled_frames: list[tuple[float, object]]) -> list[Cue]:
    cues: list[Cue] = []
    active_text = ""
    t_begin = 0.0
    t_last = 0.0

    for ts, region in sampled_frames:
        # Gan ham goi engine OCR cua ban tai day, vi du: raw_text = ocr_reader(region)
        _ = region
        raw_text = ""
        clean = " ".join(raw_text.split()).strip()

        if not clean:
            if active_text:
                cues.append(Cue(start=t_begin, end=t_last, text=active_text, origin="ocr"))
                active_text = ""
            continue

        if clean == active_text:
            t_last = ts
        else:
            if active_text:
                cues.append(Cue(start=t_begin, end=t_last, text=active_text, origin="ocr"))
            active_text = clean
            t_begin = ts
            t_last = ts

    if active_text:
        cues.append(Cue(start=t_begin, end=t_last + 0.5, text=active_text, origin="ocr"))
    return cues


def collect_asr_cues(wav_path: str) -> list[Cue]:
    # Gan ham goi model ASR cua ban tai day de tra ve list[Cue(start, end, text, "asr")]
    _ = wav_path
    return []


def combine_ocr_asr(ocr_list: list[Cue], asr_list: list[Cue], min_overlap: float = 0.3) -> list[Cue]:
    combined: list[Cue] = list(ocr_list)

    for item in asr_list:
        dur = max(1e-6, item.end - item.start)
        covered = False
        for ref in ocr_list:
            overlap = max(0.0, min(item.end, ref.end) - max(item.start, ref.start))
            if (overlap / dur) >= min_overlap:
                covered = True
                break
        if not covered and item.text.strip():
            combined.append(Cue(start=item.start, end=item.end, text=item.text.strip(), origin="asr"))

    combined.sort(key=lambda c: (c.start, c.end))
    return combined


def write_srt(cues: list[Cue], target_file: Path) -> None:
    blocks: list[str] = []
    for idx, cue in enumerate(cues, start=1):
        blocks.append(str(idx))
        blocks.append(f"{format_srt_timestamp(cue.start)} --> {format_srt_timestamp(cue.end)}")
        blocks.append(cue.text)
        blocks.append("")
    target_file.write_text("\n".join(blocks), encoding="utf-8")


def main() -> None:
    out_dir = Path("/kaggle/working/transcript_bundle")
    out_dir.mkdir(parents=True, exist_ok=True)

    ocr_cues = collect_ocr_cues([])
    asr_cues = collect_asr_cues("/kaggle/working/source_16k.wav")
    final_cues = combine_ocr_asr(ocr_cues, asr_cues)

    write_srt(final_cues, out_dir / "captions.srt")
    (out_dir / "captions_meta.json").write_text(
        json.dumps([c.__dict__ for c in final_cues], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"Completed acoustic transcript with {len(final_cues)} cues.")


if __name__ == "__main__":
    main()
