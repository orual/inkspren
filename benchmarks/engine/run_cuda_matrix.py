#!/usr/bin/env python3
"""Sequential CUDA engine benchmark matrix for inkspren.

Companion to run_rocm_matrix.py: it reuses that runner's prompts, `inkspren serve`
decode/needle driver, `inkspren run` prefill driver and inkspren.bench.v1 records, and
only swaps the arms. KV8, KV4 sparse and the DFlash2/DSpark drafters are ROCm-only
(docs/cli.md), so CUDA arms run the exact FP16 KV cache with and without the default
patches. The default arm keeps the ROCm name `fp16_exact` so the needle suite (which
runs only for the ROCm KV arms) covers it.

`host.git_rev` names the build that was measured, not the checkout the runner runs
from: it comes from --bin-rev, else from the git checkout holding --bin (true for
target/release builds). When the two differ, the runner's own checkout is kept as
`host.runner_git_rev`.

Every record gets an `nvidia-smi` snapshot under `host.gpu` (board, driver, vBIOS,
power limit vs default, max/current clocks, temperature). The runner refuses to start
on a non-default power limit or with other processes holding GPU memory unless told to.

Model aliases (`iq3`, `q4`) resolve through the asset cache; point INK_ASSET_CACHE at a
directory holding the pinned GGUFs to run offline.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_rocm_matrix as rm  # noqa: E402

MODEL_LABELS = {"iq3": "IQ3_XXS", "q4": "Q4_K_M", "iq2": "IQ2_XXS"}


def cuda_arms(model: str) -> dict[str, dict[str, Any]]:
    name = MODEL_LABELS.get(model, Path(model).stem)
    return {
        "fp16_exact": {
            "kv_mode": "fp16",
            "drafter": "off",
            "loop_escape": True,
            "flags": [],
            "label": f"{name} · CUDA FP16 KV (default) · loop-escape + LoopCD",
        },
        "fp16_no_patch": {
            "kv_mode": "fp16",
            "drafter": "off",
            "loop_escape": False,
            "flags": ["--no-patch"],
            "label": f"{name} · CUDA FP16 KV · --no-patch",
        },
    }


GPU_STATIC = "name,driver_version,vbios_version,power.limit,power.default_limit,clocks.max.sm,clocks.max.memory"
GPU_LIVE = "temperature.gpu,clocks.sm,clocks.mem,pstate"


def smi(query: str) -> list[str]:
    out = subprocess.run(
        ["nvidia-smi", f"--query-gpu={query}", "--format=csv,noheader,nounits", "-i", "0"],
        capture_output=True, text=True, check=True,
    ).stdout
    return [v.strip() for v in out.strip().split(",")]


def gpu_snapshot() -> dict[str, Any]:
    try:
        name, driver, vbios, plimit, pdefault, max_sm, max_mem = smi(GPU_STATIC)
        temp, sm, mem, pstate = smi(GPU_LIVE)
    except (OSError, subprocess.CalledProcessError, ValueError):
        return {}
    return {
        "name": name, "driver": driver, "vbios": vbios,
        "power_limit_w": float(plimit), "power_default_limit_w": float(pdefault),
        "max_sm_mhz": int(max_sm), "max_mem_mhz": int(max_mem),
        "temp_c": int(temp), "sm_mhz": int(sm), "mem_mhz": int(mem), "pstate": pstate,
    }


def binary_rev(bin_path: Path) -> str:
    """Short git rev of the checkout that holds bin_path, or "unknown"."""
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=bin_path.resolve().parent, stderr=subprocess.DEVNULL, text=True,
        ).strip() or "unknown"
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def other_gpu_processes() -> list[str]:
    out = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader,nounits"],
        capture_output=True, text=True,
    ).stdout
    busy = []
    for line in out.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) == 3 and parts[2].isdigit() and int(parts[2]) >= 1024:
            busy.append(f"pid {parts[0]} {parts[1]} ({parts[2]} MiB)")
    return busy


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bin", type=Path, default=rm.REPO_ROOT / "target" / "release" / "inkspren")
    ap.add_argument("--bin-rev", help="git rev the binary was built from (default: rev of the checkout holding --bin)")
    ap.add_argument("--model", default="iq3")
    ap.add_argument("--suites", nargs="+", default=["decode", "prefill", "needle"],
                    choices=["decode", "prefill", "needle", "writing"])
    ap.add_argument("--arms", nargs="+", default=["fp16_exact", "fp16_no_patch"],
                    choices=["fp16_exact", "fp16_no_patch"])
    ap.add_argument("--decode-modes", nargs="+", default=["greedy", "sampled"], choices=["greedy", "sampled"])
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--prefill-lengths", nargs="+", type=int, default=[2400, 11400, 32700])
    ap.add_argument("--needle-contexts", nargs="+", type=int, default=[4000, 16000])
    ap.add_argument("--out-prefix", default="cuda_matrix")
    ap.add_argument("--truncate", action="store_true")
    ap.add_argument("--allow-nonstock", action="store_true", help="run with a non-default power limit")
    ap.add_argument("--allow-busy-gpu", action="store_true", help="run while other processes hold >=1 GiB of VRAM")
    args = ap.parse_args()

    if not args.bin.exists():
        sys.exit(f"binary not found: {args.bin}")
    bin_rev = args.bin_rev or binary_rev(args.bin)
    print(f"[bin] {args.bin} @ {bin_rev}", flush=True)
    gpu = gpu_snapshot()
    if not gpu:
        sys.exit("nvidia-smi not available; this runner is for CUDA hosts")
    print(f"[gpu] {gpu}", flush=True)
    if gpu["power_limit_w"] != gpu["power_default_limit_w"] and not args.allow_nonstock:
        sys.exit(f"power limit {gpu['power_limit_w']} W != default {gpu['power_default_limit_w']} W (use --allow-nonstock)")
    if (busy := other_gpu_processes()) and not args.allow_busy_gpu:
        sys.exit("other GPU processes hold VRAM: " + "; ".join(busy) + " (use --allow-busy-gpu)")

    # Reuse the ROCm drivers with CUDA arms, the measured build's rev and a GPU snapshot
    # on every record.
    rm.DEFAULT_ARMS = cuda_arms(args.model)
    make_record = rm.make_record

    def make_record_with_gpu(**kwargs: Any) -> dict[str, Any]:
        rec = make_record(**kwargs)
        runner_rev = rec["host"]["git_rev"]
        rec["host"]["git_rev"] = bin_rev
        if runner_rev != bin_rev:
            rec["host"]["runner_git_rev"] = runner_rev
        rec["host"]["gpu"] = gpu_snapshot()
        return rec

    rm.make_record = make_record_with_gpu

    rm.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    suites = set(args.suites)
    out_paths = {s: rm.RESULTS_DIR / f"{args.out_prefix}_{s}.jsonl" for s in ("decode", "prefill", "needle", "writing")}
    if args.truncate:
        for s in suites:
            out_paths[s].unlink(missing_ok=True)
    if suites & {"decode", "needle", "writing"}:
        for arm_name in args.arms:
            rm.run_serve_arm(
                args.bin, args.model, arm_name,
                suites=suites, decode_modes=args.decode_modes, max_tokens=args.max_tokens,
                needle_contexts=args.needle_contexts, out_paths=out_paths,
            )
    if "prefill" in suites:
        rm.run_prefill_suite(args.bin, args.model, args.arms, out_paths["prefill"], args.prefill_lengths)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
