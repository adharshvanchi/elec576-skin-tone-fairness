"""Environment check for the skin-tone fairness project.

Reports the Python / PyTorch / CUDA setup, checks the GPU, disk space and
repo location, then times one mixed-precision training step for each candidate
backbone (random weights, so nothing is downloaded). Results are written to
results/env_check.json.

Usage:
    python scripts/check_env.py                 # full check on the CUDA GPU
    python scripts/check_env.py --batch-size 16 # if batch 32 runs out of memory
    python scripts/check_env.py --cpu-test      # tiny CPU run to test the script itself
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
MIN_PYTHON = (3, 10)
MIN_FREE_DISK_GB = 20  # F17k images + checkpoints + headroom

# Candidate backbones for B3: (label, timm model name, extra kwargs)
BACKBONES = [
    ("resnet50", "resnet50", {}),
    ("dinov2_vit_s14", "vit_small_patch14_dinov2", {"img_size": 224}),
]


def status(ok: bool | None) -> str:
    return {True: "PASS", False: "FAIL", None: "WARN"}[ok]


def check_python() -> dict:
    v = sys.version_info
    ok = (v.major, v.minor) >= MIN_PYTHON
    return {"version": platform.python_version(), "ok": ok}


def check_location() -> dict:
    path = str(REPO_ROOT)
    on_windows_mount = path.startswith("/mnt/")
    return {
        "repo_path": path,
        "on_windows_mount": on_windows_mount,
        "ok": None if on_windows_mount else True,
        "note": "Move the repo into the WSL filesystem (e.g. ~/projects) for fast image loading."
        if on_windows_mount
        else "",
    }


def check_disk() -> dict:
    free_gb = shutil.disk_usage(REPO_ROOT).free / 1e9
    return {"free_gb": round(free_gb, 1), "min_gb": MIN_FREE_DISK_GB, "ok": free_gb >= MIN_FREE_DISK_GB or None}


def check_torch() -> dict:
    try:
        import torch
    except ImportError:
        return {"ok": False, "error": "torch is not installed; install the CUDA build from pytorch.org"}

    info = {
        "torch": torch.__version__,
        "cuda_build": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "cudnn": torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None,
    }
    if info["cuda_available"]:
        props = torch.cuda.get_device_properties(0)
        info.update(
            gpu_name=props.name,
            gpu_memory_gb=round(props.total_memory / 1e9, 2),
            compute_capability=f"{props.major}.{props.minor}",
            bf16_supported=torch.cuda.is_bf16_supported(),
        )
    info["ok"] = info["cuda_available"]
    return info


def check_packages() -> dict:
    import importlib

    names = ["timm", "torchvision", "numpy", "pandas", "sklearn", "PIL", "yaml", "tqdm", "requests", "matplotlib", "tensorboard"]
    found, missing = {}, []
    for name in names:
        try:
            mod = importlib.import_module(name)
            found[name] = getattr(mod, "__version__", "installed")
        except ImportError:
            missing.append(name)
    return {"versions": found, "missing": missing, "ok": not missing}


def benchmark(batch_size: int, steps: int, device_name: str) -> list[dict]:
    import timm
    import torch

    device = torch.device(device_name)
    use_amp = device.type == "cuda"
    results = []

    for label, model_name, kwargs in BACKBONES:
        entry = {"backbone": label, "timm_name": model_name, "batch_size": batch_size, "image_size": 224}
        model = None
        try:
            model = timm.create_model(model_name, pretrained=False, num_classes=2, **kwargs).to(device)
            model.train()
            opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
            scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
            x = torch.randn(batch_size, 3, 224, 224, device=device)
            y = torch.randint(0, 2, (batch_size,), device=device)

            if device.type == "cuda":
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()

            times = []
            for step in range(steps + 1):  # first step is warm-up
                if device.type == "cuda":
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                opt.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                    loss = torch.nn.functional.cross_entropy(model(x), y)
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
                if device.type == "cuda":
                    torch.cuda.synchronize()
                if step > 0:
                    times.append(time.perf_counter() - t0)

            entry["params_millions"] = round(sum(p.numel() for p in model.parameters()) / 1e6, 1)
            entry["sec_per_step"] = round(sum(times) / len(times), 4)
            entry["images_per_sec"] = round(batch_size / entry["sec_per_step"], 1)
            if device.type == "cuda":
                entry["peak_memory_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
            entry["ok"] = bool(torch.isfinite(loss).item())
        except torch.cuda.OutOfMemoryError:
            entry.update(ok=False, error=f"out of memory at batch {batch_size}; retry with --batch-size {batch_size // 2}")
        except Exception as exc:  # report and continue with the next backbone
            entry.update(ok=False, error=f"{type(exc).__name__}: {exc}")
        finally:
            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()
        results.append(entry)
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--steps", type=int, default=10, help="timed training steps per backbone")
    parser.add_argument("--cpu-test", action="store_true", help="run a tiny benchmark on CPU (script self-test only)")
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "results" / "env_check.json")
    args = parser.parse_args()

    report = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "platform": platform.platform(),
        "wsl": "microsoft" in platform.release().lower(),
        "python": check_python(),
        "location": check_location(),
        "disk": check_disk(),
        "torch": check_torch(),
        "packages": check_packages(),
    }

    if report["torch"].get("cuda_available"):
        report["benchmark"] = benchmark(args.batch_size, args.steps, "cuda")
    elif args.cpu_test and report["torch"].get("torch"):
        report["benchmark"] = benchmark(batch_size=2, steps=1, device_name="cpu")
        report["benchmark_note"] = "CPU self-test only; not representative of GPU training."
    else:
        report["benchmark"] = []
        report["benchmark_note"] = "Skipped: no CUDA GPU available."

    # Summary
    print(f"\n{'Check':<26}{'Status':<8}Detail")
    print("-" * 74)
    print(f"{'Python':<26}{status(report['python']['ok']):<8}{report['python']['version']} (need >= {MIN_PYTHON[0]}.{MIN_PYTHON[1]})")
    loc = report["location"]
    print(f"{'Repo location':<26}{status(loc['ok']):<8}{loc['repo_path']} {loc['note']}")
    d = report["disk"]
    print(f"{'Free disk':<26}{status(d['ok']):<8}{d['free_gb']} GB (recommend >= {d['min_gb']} GB)")
    t = report["torch"]
    if "error" in t:
        print(f"{'PyTorch':<26}{status(False):<8}{t['error']}")
    else:
        detail = f"torch {t['torch']}, CUDA build {t['cuda_build']}"
        if t["cuda_available"]:
            detail += f", {t['gpu_name']} ({t['gpu_memory_gb']} GB)"
        else:
            detail += ", no CUDA GPU visible"
        print(f"{'PyTorch + GPU':<26}{status(t['ok']):<8}{detail}")
    p = report["packages"]
    print(f"{'Packages':<26}{status(p['ok']):<8}{'all present' if p['ok'] else 'missing: ' + ', '.join(p['missing'])}")
    for b in report["benchmark"]:
        if b.get("ok"):
            mem = f", peak {b['peak_memory_gb']} GB" if "peak_memory_gb" in b else ""
            detail = f"{b['images_per_sec']} img/s at batch {b['batch_size']}{mem}"
        else:
            detail = b.get("error", "non-finite loss")
        print(f"{'Train step ' + b['backbone']:<26}{status(b['ok']):<8}{detail}")
    if report.get("benchmark_note"):
        print(f"\nNote: {report['benchmark_note']}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2))
    print(f"\nWrote {args.out}")

    required = [report["python"]["ok"], report["torch"]["ok"], report["packages"]["ok"]]
    required += [b.get("ok", False) for b in report["benchmark"]]
    return 0 if all(required) else 1


if __name__ == "__main__":
    sys.exit(main())
