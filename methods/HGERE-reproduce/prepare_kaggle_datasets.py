#!/usr/bin/env python3
"""Prepare HGERE code and HuggingFace pretrained models for offline Kaggle upload.

Usage examples:
  python prepare_kaggle_datasets.py --zip
  python prepare_kaggle_datasets.py --models scibert bert --zip
  python prepare_kaggle_datasets.py --skip-download --zip
"""

import argparse
import os
import shutil
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

MODEL_SPECS = {
    "scibert": {
        "repo_id": "allenai/scibert_scivocab_uncased",
        "local_dir": "scibert_scivocab_uncased",
        "files": ["config.json", "pytorch_model.bin", "vocab.txt"],
        "optional_files": ["tokenizer_config.json"],
    },
    "bert": {
        "repo_id": "bert-base-uncased",
        "local_dir": "bert-base-uncased",
        "files": ["config.json", "pytorch_model.bin", "vocab.txt"],
        "optional_files": ["tokenizer_config.json"],
    },
    "albert": {
        "repo_id": "albert-xxlarge-v1",
        "local_dir": "albert-xxlarge-v1",
        "files": ["config.json", "pytorch_model.bin", "spiece.model"],
        "optional_files": ["tokenizer_config.json"],
    },
}

EXCLUDED_DIRS = {
    ".git",
    ".github",
    ".ipynb_checkpoints",
    "__pycache__",
    "apex",
    "pretrained_models",
    "kaggle_upload",
    "logs",
}

EXCLUDED_SUFFIXES = {".pyc", ".pyo"}


def format_size(num_bytes: int) -> str:
    value = float(num_bytes)
    for unit in ("B", "KB", "MB", "GB"):
        if value < 1024.0 or unit == "GB":
            return f"{value:.2f} {unit}"
        value /= 1024.0
    return f"{num_bytes} B"


def download_file(repo_id: str, filename: str, dest_path: Path, optional: bool = False) -> bool:
    if dest_path.exists() and dest_path.stat().st_size > 0:
        print(f"  [skip] {dest_path} already exists ({format_size(dest_path.stat().st_size)})")
        return True

    dest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest_path.with_suffix(dest_path.suffix + ".part")

    # Prefer huggingface_hub if installed (handles mirrors, retries, progress bars).
    try:
        from huggingface_hub import hf_hub_download

        print(f"  [hf_hub] Downloading {repo_id}/{filename} ...")
        cached_file = hf_hub_download(repo_id=repo_id, filename=filename)
        shutil.copy2(cached_file, tmp_path)
        tmp_path.replace(dest_path)
        print(f"  [ok] {dest_path} ({format_size(dest_path.stat().st_size)})")
        return True
    except ImportError:
        pass
    except Exception as exc:
        if optional:
            print(f"  [info] Optional file {repo_id}/{filename} skipped ({exc})")
            return False
        print(f"  [warn] huggingface_hub failed for {repo_id}/{filename}: {exc}; falling back to urllib...")

    url = f"https://huggingface.co/{repo_id}/resolve/main/{filename}"
    print(f"  [urllib] Downloading {url} ...")
    req = urllib.request.Request(url, headers={"User-Agent": "HGERE-Kaggle-Prep/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=120) as resp, open(tmp_path, "wb") as out_f:
            total = resp.headers.get("Content-Length")
            total_bytes = int(total) if total and total.isdigit() else None
            downloaded = 0
            chunk_size = 1024 * 1024
            while True:
                chunk = resp.read(chunk_size)
                if not chunk:
                    break
                out_f.write(chunk)
                downloaded += len(chunk)
                if total_bytes and total_bytes >= 10 * 1024 * 1024:
                    pct = downloaded * 100.0 / total_bytes
                    print(
                        f"\r    {format_size(downloaded)} / {format_size(total_bytes)} ({pct:.1f}%)",
                        end="",
                        flush=True,
                    )
            if total_bytes and total_bytes >= 10 * 1024 * 1024:
                print()
        tmp_path.replace(dest_path)
        print(f"  [ok] {dest_path} ({format_size(dest_path.stat().st_size)})")
        return True
    except urllib.error.HTTPError as exc:
        if tmp_path.exists():
            tmp_path.unlink()
        if optional and exc.code in (404, 410):
            print(f"  [info] Optional file {filename} not found on HuggingFace (HTTP {exc.code}).")
            return False
        raise RuntimeError(f"Failed to download {url}: HTTP {exc.code}") from exc
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise


def download_models(repo_root: Path, model_keys: list[str]) -> None:
    models_root = repo_root / "pretrained_models"
    models_root.mkdir(parents=True, exist_ok=True)
    for key in model_keys:
        spec = MODEL_SPECS[key]
        target_dir = models_root / spec["local_dir"]
        print(f"\n==> Preparing model '{key}' ({spec['repo_id']}) -> {target_dir}")
        for fname in spec["files"]:
            download_file(spec["repo_id"], fname, target_dir / fname, optional=False)
        for fname in spec.get("optional_files", []):
            download_file(spec["repo_id"], fname, target_dir / fname, optional=True)


def build_code_zip(repo_root: Path, out_zip: Path) -> None:
    out_zip.parent.mkdir(parents=True, exist_ok=True)
    file_count = 0
    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for root, dirs, files in os.walk(repo_root):
            dirs[:] = sorted(d for d in dirs if d not in EXCLUDED_DIRS)
            root_path = Path(root)
            for fname in sorted(files):
                fpath = root_path / fname
                if fpath.suffix in EXCLUDED_SUFFIXES:
                    continue
                if fpath == out_zip:
                    continue
                arcname = fpath.relative_to(repo_root).as_posix()
                zf.write(fpath, arcname)
                file_count += 1
    print(f"[zip] Created {out_zip} ({file_count} files, {format_size(out_zip.stat().st_size)})")


def build_models_zip(repo_root: Path, out_zip: Path, model_keys: list[str]) -> None:
    models_root = repo_root / "pretrained_models"
    if not models_root.exists():
        raise FileNotFoundError(f"{models_root} does not exist. Run without --skip-download first.")

    out_zip.parent.mkdir(parents=True, exist_ok=True)
    selected_dirs = {MODEL_SPECS[k]["local_dir"] for k in model_keys}
    file_count = 0
    # Store weights uncompressed/fast-deflated? ZIP_STORED is much faster on large .bin files and Kaggle extracts it quickly.
    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_STORED) as zf:
        for dir_name in sorted(selected_dirs):
            model_dir = models_root / dir_name
            if not model_dir.exists():
                print(f"[warn] Skipping missing model folder: {model_dir}")
                continue
            for root, dirs, files in os.walk(model_dir):
                dirs[:] = sorted(d for d in dirs if d not in EXCLUDED_DIRS)
                root_path = Path(root)
                for fname in sorted(files):
                    fpath = root_path / fname
                    if fpath.suffix == ".part":
                        continue
                    arcname = fpath.relative_to(models_root).as_posix()
                    zf.write(fpath, arcname)
                    file_count += 1
    print(f"[zip] Created {out_zip} ({file_count} files, {format_size(out_zip.stat().st_size)})")


def main() -> None:
    parser = argparse.ArgumentParser(description="Download HGERE pretrained models and package Kaggle Datasets.")
    parser.add_argument(
        "--models",
        nargs="+",
        choices=list(MODEL_SPECS.keys()),
        default=["scibert", "bert", "albert"],
        help="Which pretrained models to download/package (default: scibert bert albert).",
    )
    parser.add_argument(
        "--skip-download",
        action="store_true",
        help="Skip downloading from HuggingFace (use existing pretrained_models/ folder).",
    )
    parser.add_argument(
        "--zip",
        action="store_true",
        help="Create kaggle_upload/hgere-code.zip and kaggle_upload/hgere-pretrained-models.zip.",
    )
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parent
    if not args.skip_download:
        download_models(repo_root, args.models)

    if args.zip:
        upload_dir = repo_root / "kaggle_upload"
        print("\n==> Building Kaggle upload zip archives...")
        build_code_zip(repo_root, upload_dir / "hgere-code.zip")
        build_models_zip(repo_root, upload_dir / "hgere-pretrained-models.zip", args.models)
        print(
            "\nDone! Next steps on Kaggle (offline mode):\n"
            "1. Create Dataset 1 (e.g., 'hgere-code') and upload kaggle_upload/hgere-code.zip\n"
            "2. Create Dataset 2 (e.g., 'hgere-pretrained-models') and upload kaggle_upload/hgere-pretrained-models.zip\n"
            "3. Upload kaggle_hgere_reproduce.ipynb to Kaggle, attach both Datasets, select GPU RTX PRO 6000, keep Internet OFF, and Run All."
        )
    else:
        print(
            "\nModels are ready under pretrained_models/. "
            "Run with --zip if you want ready-to-upload zip files in kaggle_upload/."
        )


if __name__ == "__main__":
    main()
