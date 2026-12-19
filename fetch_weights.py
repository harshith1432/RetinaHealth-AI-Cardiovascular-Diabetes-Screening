"""Download the fine-tuned DR ensemble weights listed in weights_manifest.json.

Only files that are missing or whose SHA-256 differs from the manifest are
downloaded, so re-running after an update fetches just the changed weights.
Exit code: 0 = all weights present and verified, 1 = something is missing.
"""
import hashlib
import json
import os
import sys
import time
import urllib.request

ROOT = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(ROOT, "models", "retinal_classifier")
MANIFEST = os.path.join(MODEL_DIR, "weights_manifest.json")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(url, dest):
    tmp = dest + ".part"
    with urllib.request.urlopen(url, timeout=60) as resp, open(tmp, "wb") as out:
        total = int(resp.headers.get("Content-Length") or 0)
        done, start = 0, time.time()
        while True:
            chunk = resp.read(1 << 20)
            if not chunk:
                break
            out.write(chunk)
            done += len(chunk)
            speed = done / max(time.time() - start, 1e-6) / 1e6
            if total:
                pct = done * 100 // total
                bar = "#" * (pct // 4) + "-" * (25 - pct // 4)
                print(f"\r      [{bar}] {pct:3d}%  {done/1e6:6.1f}/{total/1e6:.1f} MB  {speed:5.1f} MB/s",
                      end="", flush=True)
            else:
                print(f"\r      {done/1e6:6.1f} MB  {speed:5.1f} MB/s", end="", flush=True)
    print()
    os.replace(tmp, dest)


def main():
    with open(MANIFEST, encoding="utf-8") as f:
        manifest = json.load(f)
    base = manifest["release_url"].rstrip("/")
    files = manifest["files"]
    ok = True
    for i, item in enumerate(files, 1):
        name, want = item["name"], item["sha256"]
        dest = os.path.join(MODEL_DIR, name)
        tag = f"  [{i}/{len(files)}] {name}"
        if os.path.exists(dest) and sha256(dest) == want:
            print(f"{tag}: up to date")
            continue
        print(f"{tag}: downloading...")
        try:
            download(f"{base}/{name}", dest)
        except Exception as e:  # network error, 404, etc.
            print(f"      FAILED: {e}")
            ok = False
            continue
        if sha256(dest) != want:
            print("      FAILED: checksum mismatch, file removed")
            os.remove(dest)
            ok = False
        else:
            print("      verified")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
