#!/usr/bin/env python3
"""
Download prebuilt llama.cpp (`llama-server`) and a quantized GGUF model.
Uses Python standard library only so it runs cleanly on Windows and Ubuntu 1 GB RAM VMs
with zero C++ compilation required.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import stat
import sys
import tarfile
import tempfile
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
BIN_DIR = BASE_DIR / "bin" / "llama"
MODELS_DIR = BASE_DIR / "models"

MODELS: dict[str, dict[str, str]] = {
    "qwen3-0.6b-q5": {
        "repo": "unsloth/Qwen3-0.6B-GGUF",
        "filename": "Qwen3-0.6B-Q5_K_M.gguf",
        "label": "Qwen 3 0.6B Q5_K_M (~444 MB, recommended higher-precision default for 1 GB RAM)",
    },
    "qwen3-0.6b-q6": {
        "repo": "unsloth/Qwen3-0.6B-GGUF",
        "filename": "Qwen3-0.6B-Q6_K.gguf",
        "label": "Qwen 3 0.6B Q6_K (~495 MB, maximum near-lossless precision inside 1 GB RAM)",
    },
    "qwen3-0.6b": {
        "repo": "unsloth/Qwen3-0.6B-GGUF",
        "filename": "Qwen3-0.6B-Q4_K_M.gguf",
        "label": "Qwen 3 0.6B Q4_K_M (~397 MB, lighter & faster Fast/Deep Think model)",
    },
    "qwen2.5-0.5b": {
        "repo": "Qwen/Qwen2.5-0.5B-Instruct-GGUF",
        "filename": "qwen2.5-0.5b-instruct-q4_k_m.gguf",
        "label": "Qwen 2.5 0.5B Instruct Q4_K_M (~469 MB, general-purpose instruct)",
    },
    "smollm2-360m": {
        "repo": "bartowski/SmolLM2-360M-Instruct-GGUF",
        "filename": "SmolLM2-360M-Instruct-Q4_K_M.gguf",
        "label": "SmolLM2 360M Instruct Q4_K_M (~271 MB, faster & lighter)",
    },
    "smollm2-135m": {
        "repo": "bartowski/SmolLM2-135M-Instruct-GGUF",
        "filename": "SmolLM2-135M-Instruct-Q4_K_M.gguf",
        "label": "SmolLM2 135M Instruct Q4_K_M (~105 MB, ultra-lightweight)",
    },
}

USER_AGENT = "ai-chatbot-fastapi-setup/1.0"


def _http_get_json(url: str) -> dict:
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": USER_AGENT,
            "Accept": "application/vnd.github+json",
        },
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _download_file(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    part_path = dest.with_suffix(dest.suffix + ".part")

    existing_size = part_path.stat().st_size if part_path.exists() else 0
    headers = {"User-Agent": USER_AGENT}
    if existing_size > 0:
        headers["Range"] = f"bytes={existing_size}-"

    req = urllib.request.Request(url, headers=headers)
    try:
        resp = urllib.request.urlopen(req, timeout=60)
    except urllib.error.HTTPError as exc:
        if exc.code == 416 and existing_size > 0:
            # Server rejected Range; restart cleanly
            part_path.unlink(missing_ok=True)
            existing_size = 0
            resp = urllib.request.urlopen(
                urllib.request.Request(url, headers={"User-Agent": USER_AGENT}),
                timeout=60,
            )
        else:
            raise

    with resp:
        resumed = resp.status == 206 and existing_size > 0
        if not resumed and existing_size > 0:
            existing_size = 0

        content_length = resp.headers.get("Content-Length")
        total_size = (existing_size + int(content_length)) if content_length else None
        mode = "ab" if resumed else "wb"

        downloaded = existing_size
        chunk_size = 1024 * 1024  # 1 MB chunks (low RAM footprint)
        with open(part_path, mode) as out:
            while True:
                chunk = resp.read(chunk_size)
                if not chunk:
                    break
                out.write(chunk)
                downloaded += len(chunk)
                if total_size:
                    pct = min(100.0, (downloaded / total_size) * 100.0)
                    mb_done = downloaded / (1024 * 1024)
                    mb_total = total_size / (1024 * 1024)
                    print(
                        f"\r  Downloading {dest.name}: {mb_done:6.1f} / {mb_total:6.1f} MB ({pct:5.1f}%)",
                        end="",
                        flush=True,
                    )
                else:
                    mb_done = downloaded / (1024 * 1024)
                    print(f"\r  Downloading {dest.name}: {mb_done:6.1f} MB", end="", flush=True)
        print()

    part_path.replace(dest)


def _pick_llama_asset(assets: list[dict]) -> dict | None:
    sys_name = platform.system().lower()
    machine = platform.machine().lower()

    if sys_name == "windows":
        patterns = ["-bin-win-cpu-x64.zip", "-bin-win-avx2-x64.zip", "-bin-win-noavx-x64.zip"]
    elif sys_name == "linux":
        if "aarch64" in machine or "arm64" in machine:
            patterns = ["-bin-ubuntu-arm64.tar.gz", "-bin-ubuntu-arm64.zip"]
        else:
            patterns = ["-bin-ubuntu-x64.tar.gz", "-bin-ubuntu-x64.zip"]
    elif sys_name == "darwin":
        arch = "arm64" if ("arm" in machine or "aarch64" in machine) else "x64"
        patterns = [f"-bin-macos-{arch}.tar.gz", f"-bin-macos-{arch}.zip"]
    else:
        raise RuntimeError(f"Unsupported platform: {sys_name} ({machine})")

    for suffix in patterns:
        for asset in assets:
            name = asset.get("name", "")
            if name.endswith(suffix) and "cuda" not in name.lower() and "vulkan" not in name.lower():
                return asset

    return None


def _should_keep_binary_file(filename: str) -> bool:
    lower = filename.lower()
    if lower in ("llama-server", "llama-server.exe"):
        return True
    if lower.endswith(".dll") or lower.endswith(".dylib"):
        return True
    if ".so" in lower and (lower.endswith(".so") or ".so." in lower):
        return True
    return False


def _extract_llama_archive(archive_path: Path, target_dir: Path) -> Path:
    if target_dir.exists():
        shutil.rmtree(target_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    if archive_path.name.endswith(".zip"):
        with zipfile.ZipFile(archive_path, "r") as zf:
            for info in zf.infolist():
                if info.is_dir():
                    continue
                fname = Path(info.filename).name
                if not _should_keep_binary_file(fname):
                    continue
                out_path = target_dir / fname
                with zf.open(info, "r") as src, open(out_path, "wb") as dst:
                    shutil.copyfileobj(src, dst)
    else:
        with tarfile.open(archive_path, "r:*") as tf:
            members = tf.getmembers()
            # First extract regular files, then recreate symlinks in the flat target_dir
            symlinks: list[tuple[str, str]] = []
            for member in members:
                fname = Path(member.name).name
                if not _should_keep_binary_file(fname):
                    continue
                out_path = target_dir / fname
                if member.issym():
                    symlinks.append((fname, Path(member.linkname).name))
                elif member.isfile():
                    src = tf.extractfile(member)
                    if src is not None:
                        with src, open(out_path, "wb") as dst:
                            shutil.copyfileobj(src, dst)
                        if fname == "llama-server":
                            out_path.chmod(out_path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)

            for link_name, target_name in symlinks:
                link_path = target_dir / link_name
                if not link_path.exists():
                    try:
                        os.symlink(target_name, link_path)
                    except OSError:
                        # Fallback if symlinks unsupported: copy target file
                        target_file = target_dir / target_name
                        if target_file.exists():
                            shutil.copy2(target_file, link_path)

    binary_name = "llama-server.exe" if os.name == "nt" else "llama-server"
    binary_path = target_dir / binary_name
    if not binary_path.exists():
        raise RuntimeError(f"Extraction succeeded, but {binary_path} was not found in archive.")

    if os.name != "nt":
        binary_path.chmod(binary_path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)

    return binary_path


def install_llama_server(force: bool = False) -> Path:
    binary_name = "llama-server.exe" if os.name == "nt" else "llama-server"
    existing = BIN_DIR / binary_name
    if existing.exists() and not force:
        print(f"[OK] llama-server already installed at {existing}")
        return existing

    print("[1/2] Fetching recent ggml-org/llama.cpp releases...")
    releases = _http_get_json("https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=10")
    tag = "unknown"
    asset = None
    for release in releases:
        if release.get("draft"):
            continue
        candidate = _pick_llama_asset(release.get("assets", []))
        if candidate is not None:
            tag = release.get("tag_name", "unknown")
            asset = candidate
            break

    if asset is None:
        raise RuntimeError(
            f"Could not find a prebuilt CPU llama.cpp asset for {platform.system()}/{platform.machine()} "
            "in the latest 10 GitHub releases."
        )
    print(f"  Selected release {tag}: {asset['name']}")

    with tempfile.TemporaryDirectory() as tmpdir:
        archive_path = Path(tmpdir) / asset["name"]
        _download_file(asset["browser_download_url"], archive_path)
        print(f"  Extracting llama-server & runtime libs into {BIN_DIR}...")
        binary_path = _extract_llama_archive(archive_path, BIN_DIR)

    print(f"[OK] Installed llama-server to {binary_path}")
    return binary_path


def install_model(preset_id: str, force: bool = False) -> Path:
    model_info = MODELS[preset_id]
    dest = MODELS_DIR / model_info["filename"]
    if dest.exists() and not force:
        size_mb = dest.stat().st_size / (1024 * 1024)
        print(f"[OK] Model already downloaded: {dest} ({size_mb:.1f} MB)")
        return dest

    url = f"https://huggingface.co/{model_info['repo']}/resolve/main/{model_info['filename']}"
    print(f"[2/2] Downloading model preset '{preset_id}': {model_info['label']}")
    _download_file(url, dest)
    print(f"[OK] Saved GGUF model to {dest}")
    return dest


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Download prebuilt llama-server binary and quantized GGUF model."
    )
    parser.add_argument(
        "--model",
        choices=list(MODELS.keys()),
        default="qwen3-0.6b-q5",
        help="Model preset to download (default: qwen3-0.6b-q5).",
    )
    parser.add_argument("--skip-binary", action="store_true", help="Skip downloading llama-server.")
    parser.add_argument("--skip-model", action="store_true", help="Skip downloading the GGUF model.")
    parser.add_argument("--force", action="store_true", help="Re-download even if files already exist.")
    args = parser.parse_args()

    try:
        if not args.skip_binary:
            install_llama_server(force=args.force)
        if not args.skip_model:
            install_model(args.model, force=args.force)
    except Exception as exc:
        print(f"\n[ERROR] Setup failed: {exc}", file=sys.stderr)
        return 1

    print("\nSetup complete! Next steps:")
    print("  1. Copy .env.example to .env (if not already done)")
    print("  2. Run: fastapi dev app/main.py")
    print("  3. Open: http://127.0.0.1:8000")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
