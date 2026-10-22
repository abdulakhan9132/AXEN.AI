from pathlib import Path
import hashlib

ROOT = Path(__file__).resolve().parents[1]

ASSETS = {
    "historical_checkpoint": (
        "outputs/training/runs/"
        "basic_english_followup_20261020_v1_conditional/"
        "block_02/best_model.pt",
        "62cee5fc33b620bf9c53a1a7d614ddc6ebfcd82c944522e954f8f707d58e0583",
    ),
    "tokenizer": (
        "data/training/aexn_bpe_v2_4096.json",
        "82241810c3cd87768ebeea0354086b445aa61d8bef2d87714d4dc4a8f35131ab",
    ),
}

def main():
    for name, (relative_path, expected) in ASSETS.items():
        path = ROOT / relative_path

        if not path.is_file():
            raise FileNotFoundError(path)

        digest = hashlib.sha256(path.read_bytes()).hexdigest()

        if digest != expected:
            raise RuntimeError(
                f"{name}: SHA-256 mismatch"
            )

        print(f"PASS: {name}")

    print("Historical assets preserved.")

if __name__ == "__main__":
    main()
