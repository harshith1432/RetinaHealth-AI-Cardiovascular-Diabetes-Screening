"""Download the APTOS 2019 dataset (train.csv + train_images/) into dataset_aptos/.

Source: Hugging Face dataset RohanAi/Aptos-blindness-detection (Apache-2.0).
Files already present are skipped, so an interrupted download resumes.
Only needed for retraining (train_dr_model.py --aptos); the app does not use it.
"""
import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
DEST = os.path.join(ROOT, "dataset_aptos")
REPO = "RohanAi/Aptos-blindness-detection"
EXPECTED = 3662


def count_images():
    folder = os.path.join(DEST, "train_images")
    if not os.path.isdir(folder):
        return 0
    return sum(1 for f in os.listdir(folder) if f.lower().endswith(".png"))


def main():
    have = count_images()
    if have >= EXPECTED and os.path.exists(os.path.join(DEST, "train.csv")):
        print(f"      APTOS already complete: {have} images")
        return 0
    print(f"      APTOS images present: {have}/{EXPECTED}. Downloading the rest...")
    from huggingface_hub import snapshot_download
    snapshot_download(
        repo_id=REPO,
        repo_type="dataset",
        local_dir=DEST,
        allow_patterns=["train.csv", "train_images/*"],
        max_workers=8,
    )
    have = count_images()
    print(f"      APTOS images now: {have}/{EXPECTED}")
    return 0 if have >= EXPECTED else 1


if __name__ == "__main__":
    sys.exit(main())
