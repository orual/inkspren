#!/usr/bin/env python3
"""Run SWE-bench Verified and SWE-bench Pro v2 (Hard) via official mini-swe-agent==2.4.6
against local `inkspren serve` on a single GPU.

Single-GPU discipline: runs strictly `--workers 1` against local loopback
`inkspren serve --model iq3 --parking-ram-mib 32768`, with `X-Session-ID` for
full RAM prefix-cache reuse and `10M` context / `1M` output caps.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT / "benchmarks"))
import schema  # noqa: E402

CACHE_DIR = Path.home() / ".cache" / "inkspren-bench"
SWEBENCH_RUNS_ROOT = CACHE_DIR / "swebench-runs"
DEFAULT_MODEL_ID = "inkling-2-mini"


def pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def wait_for_server(base_url: str, timeout_s: float = 180.0) -> None:
    deadline = time.time() + timeout_s
    url = f"{base_url.rstrip('/')}/v1/models"
    last_err: Exception | None = None
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=3.0) as r:
                if r.status == 200:
                    return
        except Exception as e:
            last_err = e
        time.sleep(0.5)
    raise RuntimeError(f"inkspren serve not ready at {url}: {last_err}")


def litellm_registry_payload(model_id: str, provider: str = "anthropic") -> dict[str, Any]:
    entry = {
        "max_tokens": 1000000,
        "max_input_tokens": 10000000,
        "max_output_tokens": 1000000,
        "input_cost_per_token": 0.0,
        "output_cost_per_token": 0.0,
        "litellm_provider": provider,
        "mode": "chat",
        "supports_function_calling": True,
        "supports_parallel_function_calling": True,
        "supports_prompt_caching": True,
        "supports_reasoning": True,
    }
    return {model_id: entry, f"{provider}/{model_id}": entry}


def load_albedo_daemon() -> tuple[str, str]:
    daemon_path = Path.home() / ".albedo" / "daemon.json"
    d = json.loads(daemon_path.read_text(encoding="utf-8"))
    url = str(d.get("url") or d.get("base_url") or f"http://127.0.0.1:{d.get('port', 34977)}").rstrip("/")
    tok = str(d.get("token") or d.get("bearer_token") or "")
    return url, tok


def ensure_swebench_pro_hard_dataset() -> Path:
    """Download & cache the 51 ScaleAI/SWE-bench_Pro `hard` rows in a HF-loadable dir for mini-extra swebench."""
    ds_dir = CACHE_DIR / "swebench_pro_hard_ds"
    ds_dir.mkdir(parents=True, exist_ok=True)
    out = ds_dir / "test.json"
    if out.exists():
        rows = json.loads(out.read_text(encoding="utf-8"))
        if len(rows) >= 51:
            return ds_dir
    tok_path = Path.home() / ".cache" / "huggingface" / "token"
    hdr = {"Authorization": f"Bearer {tok_path.read_text().strip()}"} if tok_path.exists() else {}
    url = "https://datasets-server.huggingface.co/rows?dataset=ScaleAI/SWE-bench_Pro&config=hard&split=test&offset=0&length=100"
    req = urllib.request.Request(url, headers=hdr)
    with urllib.request.urlopen(req, timeout=30) as r:
        data = json.loads(r.read().decode("utf-8"))
    rows = [x["row"] for x in data.get("rows", [])]
    # Normalize docker_image field so mini-extra swebench pulls directly
    for row in rows:
        if not row.get("docker_image") and row.get("dockerhub_tag"):
            row["docker_image"] = f"jefzda/sweap-images:{row['dockerhub_tag']}"
    out.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
    return ds_dir


def grade_verified_preds(preds_path: Path, run_id: str) -> dict[str, bool]:
    """Grade SWE-bench Verified predictions via official swebench Docker evaluator."""
    cmd = [
        "uvx",
        "--from",
        "swebench==4.0.4",
        "python",
        "-m",
        "swebench.harness.run_evaluation",
        "--dataset_name",
        "princeton-nlp/SWE-bench_Verified",
        "--predictions_path",
        str(preds_path),
        "--max_workers",
        "2",
        "--run_id",
        run_id,
    ]
    print(f"[swebench] grading via: {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, cwd=str(preds_path.parent), check=False)
    # swebench writes <model_name>.<run_id>.json in cwd
    results: dict[str, bool] = {}
    for rep in sorted(preds_path.parent.glob(f"*{run_id}*.json")):
        try:
            d = json.loads(rep.read_text(encoding="utf-8"))
            if "resolved_ids" in d:
                resolved = set(d.get("resolved_ids") or [])
                preds = json.loads(preds_path.read_text(encoding="utf-8"))
                for iid in preds:
                    results[iid] = iid in resolved
                return results
        except Exception:
            pass
    return results


def main() -> int:
    ap = argparse.ArgumentParser(description="Run SWE-bench Verified or Pro v2 (Hard) on local inkspren serve")
    ap.add_argument("--suite", required=True, choices=("swebench_verified", "swebench_pro_hard"))
    ap.add_argument("--slice", default="0:1", help="Instance slice (e.g. 0:1 for smoke, 0:16 for sub-sample)")
    ap.add_argument("--filter", default="", help="Optional regex filter on instance_id (passed to mini-extra swebench --filter)")
    ap.add_argument("--effort", default="high")
    ap.add_argument("--arm", default="kv8_default")
    ap.add_argument("--model", default="iq3", help="Model alias or GGUF path passed to inkspren serve (default: iq3)")
    ap.add_argument("--albedo-model", default="", help="Optional albedo proxy model ID (e.g. codex/gpt-6-luna); skips local inkspren serve")
    ap.add_argument("--workers", type=int, default=1, help="mini-extra worker count (keep 1 for local GPU; e.g. 4 for --albedo-model)")
    ap.add_argument("--step-limit", type=int, default=250, help="Agent step limit (0 = unlimited; default 250 matches upstream swebench.yaml)")
    ap.add_argument("--cartridge-dir", action="append", default=[], help="Pre-indexed .ikv cartridge directory or file for serve splicing (repeatable)")
    ap.add_argument("--cartridge-warm-tail", type=int, default=0, help="Trailing tokens of each spliced span to prefill normally for SWA/conv warmup")
    ap.add_argument("--patch", action="append", default=[], help="Runtime patch/implant passed to inkspren serve (repeatable, e.g. think-compress:5.0)")
    ap.add_argument("--extra-config", action="append", default=[], help="Additional mini-swe-agent -c config file(s)")
    ap.add_argument("--binary", default=str(REPO_ROOT / "target" / "release" / "inkspren"))
    ap.add_argument("--log-tokens", action="store_true")
    ap.add_argument("--skip-grade", action="store_true", help="Only generate predictions without running Docker test grader")
    ap.add_argument("--rebuild-report", action="store_true")
    args = ap.parse_args()

    SWEBENCH_RUNS_ROOT.mkdir(parents=True, exist_ok=True)
    ts = time.strftime("%Y%m%d_%H%M%S")
    run_id = f"{args.suite}_{args.arm}_{args.effort}_{ts}"
    out_dir = SWEBENCH_RUNS_ROOT / run_id
    out_dir.mkdir(parents=True, exist_ok=True)

    use_albedo = bool(args.albedo_model)
    albedo_token = ""
    if use_albedo:
        albedo_url, albedo_token = load_albedo_daemon()
        base_url = f"{albedo_url}/extensions/proxy/v1"
        model_spec = f"custom_openai/{args.albedo_model}"
        provider = "custom_openai"
        reg_model_id = args.albedo_model
        ink_cmd: list[str] = []
    else:
        port = pick_free_port()
        base_url = f"http://127.0.0.1:{port}"
        model_spec = f"anthropic/{DEFAULT_MODEL_ID}"
        provider = "anthropic"
        reg_model_id = DEFAULT_MODEL_ID
        ink_cmd = [
            args.binary,
            "serve",
            "--model",
            args.model,
            "--port",
            str(port),
            "--effort",
            args.effort,
            "--parking-ram-mib",
            "32768",
        ]
        if args.log_tokens:
            ink_cmd.append("--serve-log-tokens")
        for cdir in args.cartridge_dir:
            ink_cmd.extend(["--cartridge-dir", cdir])
        if args.cartridge_warm_tail > 0:
            ink_cmd.extend(["--cartridge-warm-tail", str(args.cartridge_warm_tail)])
        for patch in args.patch:
            ink_cmd.extend(["--patch", patch])

    subset_arg = "verified"
    split_arg = "test"
    if args.suite == "swebench_pro_hard":
        subset_arg = str(ensure_swebench_pro_hard_dataset())

    with tempfile.TemporaryDirectory(prefix="inkspren_swe_") as tmpdir:
        reg_path = Path(tmpdir) / "litellm_registry.json"
        reg_path.write_text(json.dumps(litellm_registry_payload(reg_model_id, provider=provider), indent=2), encoding="utf-8")

        mini_cmd = [
            "uvx",
            "--from",
            "mini-swe-agent==2.4.6",
            "mini-extra",
            "swebench",
            "--subset",
            subset_arg,
            "--split",
            split_arg,
            "--slice",
            args.slice,
            *(["--filter", args.filter] if args.filter else []),
            "--workers",
            str(max(1, args.workers if use_albedo else 1)),
            "--output",
            str(out_dir),
            "--model",
            model_spec,
            "-c",
            "swebench.yaml",
            "-c",
            "agent.cost_limit=0",
            "-c",
            f"agent.step_limit={args.step_limit}",
            "-c",
            "environment.pull_timeout=600",
            "-c",
            'environment.run_args=["--rm", "--network=none"]',
            "-c",
            f"model.litellm_model_registry={reg_path}",
            "-c",
            f"model.model_kwargs.api_base={base_url}",
        ]
        if use_albedo:
            mini_cmd.extend([
                "--model-class",
                "litellm",
                "-c",
                "model.model_kwargs.custom_llm_provider=custom_openai",
                "-c",
                'model.model_kwargs.allowed_openai_params=["reasoning_effort"]',
                "-c",
                f"model.model_kwargs.reasoning_effort={args.effort}",
            ])
        else:
            mini_cmd.extend([
                "-c",
                "model.model_kwargs.api_key=inkspren-local",
                "-c",
                "model.model_kwargs.max_tokens=1000000",
                "-c",
                f"model.model_kwargs.extra_headers.X-Session-ID={run_id}",
            ])
        for cfg_path in args.extra_config:
            mini_cmd.extend(["-c", cfg_path])

        ink_proc: subprocess.Popen[bytes] | None = None
        try:
            if not use_albedo:
                print(f"[swebench] starting: {' '.join(ink_cmd)}", flush=True)
                ink_proc = subprocess.Popen(ink_cmd, cwd=str(REPO_ROOT))
                wait_for_server(base_url)

            env = os.environ.copy()
            if use_albedo:
                env["OPENAI_API_KEY"] = albedo_token
                env["OPENAI_API_BASE"] = base_url
            else:
                env.setdefault("ANTHROPIC_API_KEY", "inkspren-local")
                env["ANTHROPIC_API_BASE"] = base_url
            env["MSWEA_COST_TRACKING"] = "ignore_errors"
            print(f"[swebench] launching:\n  {' '.join(mini_cmd)}", flush=True)
            t0 = time.monotonic()
            rc = subprocess.run(mini_cmd, env=env).returncode
            wall_s = round(time.monotonic() - t0, 3)
            print(f"[swebench] mini-extra exited with code {rc} in {wall_s:.1f}s", flush=True)

            preds_path = out_dir / "preds.json"
            if preds_path.exists():
                preds = json.loads(preds_path.read_text(encoding="utf-8"))
                graded: dict[str, bool] = {}
                if not args.skip_grade and args.suite == "swebench_verified":
                    graded = grade_verified_preds(preds_path, run_id)
                out_jsonl = schema.RESULTS_DIR / f"eval_{args.suite}_{args.arm}.jsonl"
                for iid, pdata in preds.items():
                    patch_txt = str((pdata or {}).get("model_patch") or "")
                    passed = graded.get(iid, None)
                    traj_files = list((out_dir / str(iid)).glob("*.traj.json")) if (out_dir / str(iid)).exists() else []
                    steps = 0
                    exit_status = ""
                    if traj_files:
                        try:
                            info = json.loads(traj_files[0].read_text(encoding="utf-8")).get("info", {})
                            steps = int(info.get("model_stats", {}).get("api_calls", 0))
                            exit_status = str(info.get("exit_status") or "")
                        except Exception:
                            pass
                    rec = schema.make_record(
                        suite=f"eval_{args.suite}",
                        task=str(iid),
                        model=args.albedo_model if use_albedo else "inkling-2-mini-iq3",
                        config={
                            "arm": args.arm,
                            "effort": args.effort,
                            "harness": "mini-swe-agent==2.4.6",
                            "network": "none",
                            "step_limit": args.step_limit,
                            **({"kv_mode": "remote_api"} if use_albedo else {}),
                        },
                        metrics={
                            "passed": passed,
                            "has_patch": bool(patch_txt.strip()),
                            "patch_bytes": len(patch_txt.encode("utf-8")),
                            "steps": steps,
                            "exit_status": exit_status,
                            "wall_s": wall_s,
                        },
                        status="ok" if rc == 0 else f"error:{rc}",
                        notes=f"traj={traj_files[0]}" if traj_files else "",
                    )
                    schema.append_jsonl(out_jsonl, rec)
                print(
                    f"[swebench] wrote {len(preds)} records (graded={len(graded)}, passed={sum(1 for v in graded.values() if v)}) -> {out_jsonl}",
                    flush=True,
                )
                if args.rebuild_report:
                    subprocess.run([sys.executable, str(REPO_ROOT / "benchmarks" / "report" / "build_report.py")], check=True)
            return rc
        finally:
            if ink_proc is not None and ink_proc.poll() is None:
                ink_proc.send_signal(signal.SIGTERM)
                try:
                    ink_proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    ink_proc.kill()


if __name__ == "__main__":
    raise SystemExit(main())
