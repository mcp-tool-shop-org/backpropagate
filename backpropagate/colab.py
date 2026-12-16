"""Google Colab Compute Units fine-tuning & horizontal sharding (`backprop colab`).

Generates `colab-runner >= 0.4.0` (`schema_version = 1`) shard workspaces for QLoRA fine-tuning
and multi-seed / multi-slice sweeps on Google Colab GPUs — defaulting to **`T4`** (`16 GB`,
`fp16` 4-bit QLoRA on `sm_75`, `pool_ceiling = 2`) for **`2x T4` horizontal task sharding**,
with Standard-only shape guards for `L4` / `G4`.
"""

from __future__ import annotations

import json
import subprocess
import sys
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class ColabCardSpec:
    card: str
    vram_gb: int
    recommended_dtype: str
    supports_bf16: bool
    pool_ceiling: int
    allowed_shapes: tuple[str, ...]
    default_shape: str | None
    min_rate_cu_per_hr: float
    recommended_max_model_b: int


COLAB_CARDS: dict[str, ColabCardSpec] = {
    "T4": ColabCardSpec("T4", 16, "fp16", False, 2, ("standard", "high-mem"), "standard", 1.07, 8),
    "L4": ColabCardSpec("L4", 24, "bf16", True, 3, ("standard",), "standard", 1.00, 14),
    "A100": ColabCardSpec("A100", 40, "bf16", True, 3, ("standard", "high-mem"), "standard", 5.30, 32),
    "G4": ColabCardSpec("G4", 96, "bf16", True, 3, ("standard",), "standard", 10.05, 72),
    "CPU": ColabCardSpec("CPU", 0, "fp32", False, 5, ("high-mem",), "high-mem", 0.26, 1),
}


def resolve_colab_card(card: str = "T4", shape: str | None = None) -> tuple[ColabCardSpec, str | None]:
    """Validate card & shape against Colab's verified hardware matrix (guards Standard-only GPUs)."""
    norm = (card or "T4").strip().upper()
    if norm not in COLAB_CARDS:
        valid = ", ".join(sorted(COLAB_CARDS))
        raise ValueError(f"Unknown Colab card {card!r}. Expected one of: {valid}")
    spec = COLAB_CARDS[norm]
    if shape is None or not str(shape).strip():
        return spec, spec.default_shape
    norm_shape = str(shape).strip().lower()
    if norm_shape not in ("standard", "high-mem"):
        raise ValueError(f"Invalid Colab shape {shape!r}. Expected 'standard' or 'high-mem'.")
    if norm_shape not in spec.allowed_shapes:
        return spec, spec.default_shape
    return spec, norm_shape


def recommended_colab_training_config(card: str = "T4") -> dict[str, Any]:
    """Return VRAM- and compute-capability-safe QLoRA defaults for a Colab card (`fp16` on T4 `sm_75`)."""
    spec, shape = resolve_colab_card(card)
    if spec.card == "T4":
        return {
            "card": "T4",
            "shape": shape,
            "dtype": "fp16",
            "fp16": True,
            "bf16": False,
            "load_in_4bit": True,
            "batch_size": 1,
            "gradient_accumulation_steps": 8,
            "max_seq_length": 2048,
            "pool_ceiling": spec.pool_ceiling,
        }
    if spec.card == "CPU":
        return {
            "card": "CPU",
            "shape": shape,
            "dtype": "fp32",
            "fp16": False,
            "bf16": False,
            "load_in_4bit": False,
            "batch_size": 1,
            "gradient_accumulation_steps": 4,
            "max_seq_length": 512,
            "pool_ceiling": spec.pool_ceiling,
        }
    return {
        "card": spec.card,
        "shape": shape,
        "dtype": "bf16",
        "fp16": False,
        "bf16": True,
        "load_in_4bit": spec.vram_gb < 40,
        "batch_size": 2 if spec.vram_gb >= 24 else 1,
        "gradient_accumulation_steps": 4,
        "max_seq_length": 2048,
        "pool_ceiling": spec.pool_ceiling,
    }


_BACKPROP_SHARD_WORKER_PY = '''"""Self-contained Colab shard worker for backpropagate (colab-runner v0.4.0 compatible)."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", required=True)
    ap.add_argument("--out", default="shard_output.jsonl")
    ap.add_argument("--local-cpu", action="store_true")
    args = ap.parse_args()

    shard_idx = int(os.environ.get("COLAB_SHARD_INDEX", "0"))
    shard_total = max(1, int(os.environ.get("COLAB_SHARD_TOTAL", "1")))
    dtype = os.environ.get("COLAB_SHARD_DTYPE", "fp16")

    jobs = json.loads(Path(args.jobs).read_text(encoding="utf-8"))
    my_jobs = [job for i, job in enumerate(jobs) if i % shard_total == shard_idx]

    progress_dir = Path("progress")
    progress_dir.mkdir(parents=True, exist_ok=True)
    out_path = Path(args.out)

    with out_path.open("w", encoding="utf-8", newline="\\n") as fh:
        for i, job in enumerate(my_jobs):
            job_id = str(job.get("id", f"job_{i}"))
            if args.local_cpu:
                row = {
                    "id": job_id,
                    "status": "dry_ok",
                    "model": job["model"],
                    "dataset": job["dataset"],
                    "seed": job["seed"],
                    "dtype": "fp32",
                    "shard_index": shard_idx,
                    "shard_total": shard_total,
                }
            else:
                run_dir = Path("runs") / job_id
                run_dir.mkdir(parents=True, exist_ok=True)
                cmd = [
                    sys.executable, "-m", "backpropagate", "train",
                    "--model", str(job["model"]),
                    "--data", str(job["dataset"]),
                    "--output", str(run_dir),
                    "--steps", str(job.get("steps", 100)),
                    "--lora-r", str(job.get("lora_r", 16)),
                    "--batch-size", str(job.get("batch_size", 1)),
                ]
                proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
                row = {
                    "id": job_id,
                    "status": "ok" if proc.returncode == 0 else "error",
                    "returncode": proc.returncode,
                    "model": job["model"],
                    "dataset": job["dataset"],
                    "seed": job["seed"],
                    "dtype": dtype,
                    "shard_index": shard_idx,
                    "shard_total": shard_total,
                    "output_dir": str(run_dir),
                }
            fh.write(json.dumps(row, sort_keys=True) + "\\n")
            (progress_dir / f"job_{shard_idx}_{i}").write_text("done\\n", encoding="utf-8")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''


def _toml_str(val: str) -> str:
    return json.dumps(val)


def build_colab_train_workspace(
    out_dir: Path | str,
    *,
    model: str,
    dataset: str,
    seeds: Sequence[int] = (42, 43),
    card: str = "T4",
    shape: str | None = None,
    shards: int | None = None,
    workers: int | None = None,
    cap: float = 4.0,
    max_rate: float | None = None,
    wall_s: int = 3600,
    steps: int = 100,
    lora_r: int = 16,
) -> dict[str, Any]:
    """Generate a $0.00 Colab fine-tuning shard workspace (`colab-window.toml`, `jobs.json`, worker, `shard_plan.json`)."""
    if not model or not model.strip():
        raise ValueError("--model must be non-empty")
    if not dataset or not dataset.strip():
        raise ValueError("--dataset must be non-empty")
    seed_list = [int(s) for s in seeds] if seeds else [42]
    if cap <= 0:
        raise ValueError(f"--cap must be > 0 (got {cap})")
    if max_rate is not None and max_rate <= 0:
        raise ValueError(f"--max-rate must be > 0 (got {max_rate})")
    if wall_s < 60:
        raise ValueError(f"--wall-s must be >= 60 (got {wall_s})")
    if steps < 1:
        raise ValueError(f"--steps must be >= 1 (got {steps})")

    card_spec, eff_shape = resolve_colab_card(card, shape)
    train_cfg = recommended_colab_training_config(card_spec.card)
    eff_shards = int(shards) if shards is not None else min(len(seed_list), card_spec.pool_ceiling)
    if eff_shards < 1 or eff_shards > 1000:
        raise ValueError(f"--shards must be in 1..1000 (got {eff_shards})")
    if workers is not None and workers < 1:
        raise ValueError(f"--workers must be >= 1 (got {workers})")
    eff_workers = min(
        workers if workers is not None else card_spec.pool_ceiling,
        eff_shards,
        max(1, card_spec.pool_ceiling),
    )
    eff_rate = float(max_rate) if max_rate is not None else card_spec.min_rate_cu_per_hr

    out_path = Path(out_dir).resolve()
    out_path.mkdir(parents=True, exist_ok=True)
    jobs_path = out_path / "jobs.json"
    worker_path = out_path / "run_backprop_shard.py"
    toml_path = out_path / "colab-window.toml"
    plan_path = out_path / "shard_plan.json"

    jobs = [
        {
            "id": f"seed_{seed}",
            "model": model.strip(),
            "dataset": dataset.strip(),
            "seed": seed,
            "steps": int(steps),
            "lora_r": int(lora_r),
            "dtype": train_cfg["dtype"],
            "load_in_4bit": train_cfg["load_in_4bit"],
            "batch_size": train_cfg["batch_size"],
            "gradient_accumulation_steps": train_cfg["gradient_accumulation_steps"],
        }
        for seed in seed_list
    ]
    jobs_path.write_text(json.dumps(jobs, indent=2) + "\n", encoding="utf-8", newline="\n")
    worker_path.write_text(_BACKPROP_SHARD_WORKER_PY, encoding="utf-8", newline="\n")

    shape_line = f"shape = {_toml_str(eff_shape)}\n" if eff_shape else ""
    toml_text = (
        "schema_version = 1\n\n"
        "[project]\n"
        'repo = "mcp-tool-shop-org/backpropagate"\n'
        'study = "backpropagate-colab-qlora"\n'
        f'job = {_toml_str(f"qlora-{eff_shards}x-{card_spec.card.lower()}")}\n'
        'line = "backpropagate-colab-shard"\n'
        'purpose = "Horizontal sharded QLoRA fine-tuning on Google Colab Compute Units"\n\n'
        "[compute]\n"
        f"card = {_toml_str(card_spec.card)}\n"
        f"{shape_line}"
        f"max_rate = {eff_rate:.2f}\n"
        f"cap = {cap:.4f}\n"
        f"wall_s = {int(wall_s)}\n"
        "poll_s = 1.0\n"
        "setup_stall_s = 720\n"
        "progress_stall_s = 600\n\n"
        "[inputs]\n"
        'root = "."\n'
        "files = [\n"
        '  { src = "jobs.json", dst = "jobs.json" },\n'
        '  { src = "run_backprop_shard.py", dst = "run_backprop_shard.py" },\n'
        "]\n\n"
        "[job]\n"
        "setup = []\n"
        'run = ["python3 -c \'import backpropagate\' 2>/dev/null || python3 -m pip install -q backpropagate", "python3 run_backprop_shard.py --jobs jobs.json --out shard_output.jsonl"]\n'
        'cpu_dry_run = ["python3 run_backprop_shard.py --jobs jobs.json --out shard_output.jsonl --local-cpu"]\n'
        'progress_glob = "progress/job_*"\n\n'
        "[outputs]\n"
        'collect = ["shard_output.jsonl"]\n'
        'salvage = ["shard_output.jsonl"]\n'
    )
    toml_path.write_text(toml_text, encoding="utf-8", newline="\n")

    plan: dict[str, Any] = {
        "schema_version": 1,
        "tool": "backpropagate",
        "spec": str(toml_path),
        "jobs_file": str(jobs_path),
        "worker_script": str(worker_path),
        "card": asdict(card_spec),
        "shape": eff_shape,
        "training_defaults": train_cfg,
        "shards": eff_shards,
        "workers": eff_workers,
        "total_jobs": len(jobs),
        "cap_total_cu": round(float(cap), 6),
        "cap_per_shard_cu": round(float(cap) / eff_shards, 6),
        "max_rate_cu_per_hr": eff_rate,
        "wall_s": int(wall_s),
        "colab_runner_commands": {
            "plan": [
                "python3", "-m", "colab_runner", "shard", "plan",
                "--spec", str(toml_path), "--out-dir", str(out_path / "shards"),
                "--shards", str(eff_shards), "--workers", str(eff_workers),
                "--card", card_spec.card, "--cap", str(cap),
                "--max-rate", f"{eff_rate:.2f}", "--input", str(jobs_path),
            ],
            "run_dry": [
                "python3", "-m", "colab_runner", "shard", "run",
                "--spec", str(toml_path), "--out-dir", str(out_path / "shards"),
                "--shards", str(eff_shards), "--workers", str(eff_workers),
                "--card", card_spec.card, "--cap", str(cap),
                "--max-rate", f"{eff_rate:.2f}", "--dry",
            ],
            "run_local_cpu": [
                "python3", "-m", "colab_runner", "shard", "run",
                "--spec", str(toml_path), "--out-dir", str(out_path / "shards"),
                "--shards", str(eff_shards), "--workers", str(eff_workers),
                "--card", card_spec.card, "--cap", str(cap),
                "--max-rate", f"{eff_rate:.2f}", "--local-cpu",
            ],
            "merge": [
                "python3", "-m", "colab_runner", "shard", "merge",
                "--out-dir", str(out_path / "shards"),
                "--output", "shard_output.jsonl",
                "--dest", str(out_path / "merged_shards.jsonl"),
            ],
        },
    }
    plan_path.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8", newline="\n")
    return plan


SubprocessRunner = Callable[[list[str]], subprocess.CompletedProcess[str]]


def _default_runner(cmd: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, capture_output=True, text=True, check=False)


def run_colab_shard_run(
    spec_path: Path | str,
    out_dir: Path | str,
    *,
    shards: int = 2,
    workers: int | None = None,
    card: str = "T4",
    shape: str | None = None,
    cap: float = 4.0,
    max_rate: float | None = None,
    wall_s: int | None = None,
    dry: bool = False,
    local_cpu: bool = False,
    resume: bool = False,
    python_exe: str | None = None,
    runner: SubprocessRunner | None = None,
) -> dict[str, Any]:
    """Delegate sharded training execution to `python -m colab_runner shard run`."""
    spec = Path(spec_path).resolve()
    if not spec.is_file():
        raise FileNotFoundError(f"colab-window.toml not found: {spec}")
    if dry and local_cpu:
        raise ValueError("--dry and --local-cpu are mutually exclusive")
    card_spec, eff_shape = resolve_colab_card(card, shape)
    eff_workers = min(workers if workers is not None else card_spec.pool_ceiling, shards, max(1, card_spec.pool_ceiling))
    eff_rate = float(max_rate) if max_rate is not None else card_spec.min_rate_cu_per_hr

    cmd = [
        python_exe or sys.executable,
        "-m",
        "colab_runner",
        "shard",
        "run",
        "--spec",
        str(spec),
        "--out-dir",
        str(Path(out_dir).resolve()),
        "--shards",
        str(shards),
        "--workers",
        str(eff_workers),
        "--card",
        card_spec.card,
        "--cap",
        str(cap),
        "--max-rate",
        f"{eff_rate:.2f}",
    ]
    if eff_shape:
        cmd.extend(["--shape", eff_shape])
    if wall_s is not None:
        cmd.extend(["--wall-s", str(wall_s)])
    if dry:
        cmd.append("--dry")
    if local_cpu:
        cmd.append("--local-cpu")
    if resume:
        cmd.append("--resume")

    proc = (runner or _default_runner)(cmd)
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout or "").strip()
        if "No module named colab_runner" in detail:
            raise RuntimeError(
                "colab-runner>=0.4.0 is required to run Colab shards "
                "(install colab-runner or run inside WSL with colab-runner on PYTHONPATH)."
            )
        raise RuntimeError(f"colab_runner shard run failed (rc={proc.returncode}): {detail[:300]}")

    return {
        "ok": True,
        "command": cmd,
        "card": card_spec.card,
        "shape": eff_shape,
        "dtype": card_spec.recommended_dtype,
        "shards": shards,
        "workers": eff_workers,
        "dry": dry,
        "local_cpu": local_cpu,
        "stdout": proc.stdout,
    }


def merge_colab_shard_outputs(
    shards_dir: Path | str,
    merged_out: Path | str,
    *,
    output_rel: str = "shard_output.jsonl",
) -> dict[str, Any]:
    """Deterministically merge `shard_*/outputs/<output_rel>` JSONL rows deduplicated by job `id`."""
    base = Path(shards_dir).resolve()
    if not base.is_dir():
        raise FileNotFoundError(f"Shards directory not found: {base}")

    rel_norm = output_rel.replace("\\", "/").strip()
    if not rel_norm or rel_norm.startswith("/") or ".." in Path(rel_norm).parts:
        raise ValueError(f"Invalid relative shard output path: {output_rel!r}")

    nested_shards = base / "shards"
    search_root = nested_shards if nested_shards.is_dir() and any(
        p.is_dir() and p.name.startswith("shard_") for p in nested_shards.iterdir()
    ) else base
    shard_dirs = sorted(p for p in search_root.iterdir() if p.is_dir() and p.name.startswith("shard_"))
    if not shard_dirs:
        raise ValueError(f"No shard_* subdirectories found under {base}")

    seen_ids: set[str] = set()
    rows: list[dict[str, Any]] = []
    missing_shards: list[str] = []

    for sd in shard_dirs:
        candidate = next(
            (p for p in (sd / "collected" / rel_norm, sd / "outputs" / rel_norm, sd / rel_norm) if p.is_file()),
            None,
        )
        if candidate is None:
            missing_shards.append(sd.name)
            continue
        for raw in candidate.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line:
                continue
            obj = json.loads(line)
            jid = obj.get("id") if isinstance(obj, dict) else None
            if isinstance(jid, str):
                if jid in seen_ids:
                    continue
                seen_ids.add(jid)
            rows.append(obj)

    rows.sort(key=lambda r: str(r.get("id", "")) if isinstance(r, dict) else "")
    dest = Path(merged_out).resolve()
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("w", encoding="utf-8", newline="\n") as fh:
        for row in rows:
            fh.write(json.dumps(row, sort_keys=True) + "\n")

    return {
        "ok": len(missing_shards) == 0,
        "shards_found": len(shard_dirs),
        "shards_merged": len(shard_dirs) - len(missing_shards),
        "missing_shards": missing_shards,
        "rows_written": len(rows),
        "merged_out": str(dest),
    }
