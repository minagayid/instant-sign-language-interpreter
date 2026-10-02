from __future__ import annotations

import argparse
import json
import urllib.request
from pathlib import Path

METADATA_URL = "https://raw.githubusercontent.com/dxli94/WLASL/master/start_kit/WLASL_v0.3.json"


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch WLASL metadata and build a local video manifest.")
    parser.add_argument("--output", default="data/wlasl")
    parser.add_argument("--subset", choices=["100", "300", "1000", "2000"], default="2000")
    args = parser.parse_args()
    root = Path(args.output); root.mkdir(parents=True, exist_ok=True)
    metadata_path = root / "WLASL_v0.3.json"
    if not metadata_path.exists():
        print(f"Downloading metadata from {METADATA_URL}")
        urllib.request.urlretrieve(METADATA_URL, metadata_path)
    entries = json.loads(metadata_path.read_text())
    limit = int(args.subset)
    allowed = {item["gloss"] for item in entries[:limit]}
    rows = []
    for item in entries:
        if item["gloss"] not in allowed: continue
        for instance in item["instances"]:
            rows.append({"gloss": item["gloss"], "video_id": instance["video_id"], "split": instance["split"], "signer_id": instance.get("signer_id"), "frame_start": instance.get("frame_start", 1), "frame_end": instance.get("frame_end", -1), "url": instance.get("url")})
    (root / f"manifest_wlasl{limit}.jsonl").write_text("\n".join(json.dumps(row) for row in rows) + "\n")
    (root / "README.txt").write_text("Place locally downloaded WLASL clips in videos/<video_id>.mp4. Read and agree to C-UDA-1.0.pdf before use. The project does not redistribute videos.\n")
    print(f"Wrote {len(rows)} metadata rows for WLASL{limit} to {root}")


if __name__ == "__main__":
    main()
