"""Слитые веса -> model.gguf для llama.cpp той же версии, что в базовом образе (b13075).

  python -m train.export_gguf --merged out/run1/merged --quant Q4_K_M --out models/model.gguf

Скачивает исходники llama.cpp (конвертер) и готовую сборку (llama-quantize, llama-server)
в папку tools/, конвертирует в f16 и квантует.
"""

from __future__ import annotations

import argparse
import io
import platform
import shutil
import subprocess
import sys
import tarfile
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TAG = "b13075"
TOOLS = ROOT / "tools"
REL = f"https://github.com/ggml-org/llama.cpp/releases/download/{TAG}"


def ensure_source() -> Path:
    src = TOOLS / f"llama.cpp-{TAG}"
    if not (src / "convert_hf_to_gguf.py").exists():
        TOOLS.mkdir(exist_ok=True)
        subprocess.run(["git", "clone", "--depth", "1", "--branch", TAG,
                        "https://github.com/ggml-org/llama.cpp", str(src)], check=True)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", str(src / "gguf-py"),
                    "sentencepiece", "protobuf"], check=True)
    return src


def ensure_binaries() -> Path:
    """Готовая CPU-сборка llama.cpp: llama-quantize и llama-server."""
    win = platform.system() == "Windows"
    dst = TOOLS / f"llama-bin-{TAG}"
    exe = "llama-quantize.exe" if win else "llama-quantize"
    found = list(dst.rglob(exe)) if dst.exists() else []
    if found:
        return found[0].parent
    name = f"llama-{TAG}-bin-win-cpu-x64.zip" if win else f"llama-{TAG}-bin-ubuntu-x64.tar.gz"
    print("скачиваю", name)
    blob = urllib.request.urlopen(f"{REL}/{name}").read()
    dst.mkdir(parents=True, exist_ok=True)
    if name.endswith(".zip"):
        zipfile.ZipFile(io.BytesIO(blob)).extractall(dst)
    else:
        tarfile.open(fileobj=io.BytesIO(blob)).extractall(dst)
    path = next(dst.rglob(exe))
    for f in path.parent.iterdir():
        f.chmod(0o755)
    return path.parent


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--merged", required=True)
    ap.add_argument("--quant", default="Q4_0", help="Q4_0, Q4_K_M, Q8_0, F16 ...")
    ap.add_argument("--embed-type", default="q4_0",
                    help="тип token_embd (он же выходной слой: веса связаны). По умолчанию в Q4_K_M "
                         "это q6_K — 40%% чтения памяти на токен; q4_0 даёт ~+10%% к скорости на CPU")
    ap.add_argument("--out", default=str(ROOT / "models" / "model.gguf"))
    ap.add_argument("--keep-f16", action="store_true", help="оставить промежуточный f16 GGUF")
    args = ap.parse_args()

    src, bin_dir = ensure_source(), ensure_binaries()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    f16 = out.with_suffix(".f16.gguf")
    subprocess.run([sys.executable, str(src / "convert_hf_to_gguf.py"), args.merged,
                    "--outtype", "f16", "--outfile", str(f16)], check=True)
    if args.quant.upper() == "F16":
        shutil.move(f16, out)
    else:
        quant = bin_dir / ("llama-quantize.exe" if platform.system() == "Windows" else "llama-quantize")
        cmd = [str(quant)]
        if args.embed_type:
            cmd += ["--token-embedding-type", args.embed_type]
        subprocess.run(cmd + [str(f16), str(out), args.quant], check=True)
        if not args.keep_f16:
            f16.unlink()
    print(f"готово: {out} ({out.stat().st_size / 2**20:.0f} МБ)")


if __name__ == "__main__":
    main()
