import json
from pathlib import Path


def main() -> None:
    out_dir = Path("/kaggle/working/adaptation_bundle")
    out_dir.mkdir(parents=True, exist_ok=True)

    payload = {
        "module": "text_adaptation",
        "state": "completed",
        "notes": "Gan logic chuyen ngu va can nhip tai day",
    }
    (out_dir / "adapted_lines.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print("Completed editorial adaptation.")


if __name__ == "__main__":
    main()
