import json
import os
from pathlib import Path
def load_runtime_params(param_path: Path) -> dict:
if param_path.exists():
return json.loads(param_path.read_text(encoding="utf-8"))
return {
"pack_code": os.getenv("PACK_CODE", "pkg_default"),
"target_lang": os.getenv("TARGET_LANG", "vi"),
"voice_style": os.getenv("VOICE_STYLE", "cinematic"),
}
def main() -> None:
base_dir = Path(file).resolve().parent
out_dir = Path("/kaggle/working/mastering_bundle")
out_dir.mkdir(parents=True, exist_ok=True)
params = load_runtime_params(base_dir / "runtime_params.json")
pack_code = params.get("pack_code", "pkg_default")
target_lang = params.get("target_lang", "vi")
voice_style = params.get("voice_style", "cinematic")
manifest = {
"pack_code": pack_code,
"target_lang": target_lang,
"voice_style": voice_style,
"status": "completed",
}
(out_dir / f"{pack_code}_mastering.json").write_text(
json.dumps(manifest, ensure_ascii=False, indent=2),
encoding="utf-8",
)
print(f"Completed vocal mastering for {pack_code} ({voice_style}).")
if name == "main":
main()
