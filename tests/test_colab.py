"""Tests for Google Colab T4 fp16 & 2x T4 horizontal sharding in backpropagate ($0.00)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from unittest import mock

import pytest

from backpropagate import cli, colab


def test_resolve_colab_card_and_training_defaults():
    t4, shape = colab.resolve_colab_card("T4")
    assert t4.card == "T4"
    assert t4.recommended_dtype == "fp16"
    assert t4.pool_ceiling == 2
    assert shape == "standard"

    t4_hm, t4_hm_shape = colab.resolve_colab_card("T4", "high-mem")
    assert t4_hm.card == "T4"
    assert t4_hm_shape == "high-mem"

    l4, l4_shape = colab.resolve_colab_card("L4", "high-mem")
    assert l4.recommended_dtype == "bf16"
    assert l4_shape == "standard"  # Standard-only guard

    t4_cfg = colab.recommended_colab_training_config("T4")
    assert t4_cfg["dtype"] == "fp16"
    assert t4_cfg["fp16"] is True
    assert t4_cfg["bf16"] is False
    assert t4_cfg["load_in_4bit"] is True

    cpu_cfg = colab.recommended_colab_training_config("CPU")
    assert cpu_cfg["dtype"] == "fp32"
    assert cpu_cfg["load_in_4bit"] is False

    a100_cfg = colab.recommended_colab_training_config("A100")
    assert a100_cfg["dtype"] == "bf16"
    assert a100_cfg["bf16"] is True
    assert a100_cfg["fp16"] is False
    assert a100_cfg["load_in_4bit"] is False

    with pytest.raises(ValueError, match="Unknown Colab card"):
        colab.resolve_colab_card("RTX9999")
    with pytest.raises(ValueError, match="Invalid Colab shape"):
        colab.resolve_colab_card("T4", "huge")


def test_build_colab_train_workspace_validation(tmp_path: Path):
    out = tmp_path / "bad"
    with pytest.raises(ValueError, match="--model"):
        colab.build_colab_train_workspace(out, model=" ", dataset="d.jsonl")
    with pytest.raises(ValueError, match="--dataset"):
        colab.build_colab_train_workspace(out, model="m", dataset="")
    with pytest.raises(ValueError, match="--cap"):
        colab.build_colab_train_workspace(out, model="m", dataset="d", cap=0)
    with pytest.raises(ValueError, match="--max-rate"):
        colab.build_colab_train_workspace(out, model="m", dataset="d", max_rate=0)
    with pytest.raises(ValueError, match="--wall-s"):
        colab.build_colab_train_workspace(out, model="m", dataset="d", wall_s=10)
    with pytest.raises(ValueError, match="--steps"):
        colab.build_colab_train_workspace(out, model="m", dataset="d", steps=0)
    with pytest.raises(ValueError, match="--shards"):
        colab.build_colab_train_workspace(out, model="m", dataset="d", shards=0)
    with pytest.raises(ValueError, match="--workers"):
        colab.build_colab_train_workspace(out, model="m", dataset="d", workers=0)


def test_build_colab_train_workspace_and_run_local_cpu_shards_and_merge(tmp_path: Path):
    out = tmp_path / "bp-colab"
    plan = colab.build_colab_train_workspace(
        out,
        model="Qwen/Qwen2.5-7B-Instruct",
        dataset="HuggingFaceH4/ultrachat_200k",
        seeds=(42, 43, 44, 45),
        card="T4",
        shards=2,
        workers=4,  # clamped to T4 pool ceiling (2)
        cap=5.0,
        steps=50,
    )
    assert plan["workers"] == 2
    assert plan["shards"] == 2
    assert plan["total_jobs"] == 4
    assert plan["cap_per_shard_cu"] == 2.5
    assert plan["training_defaults"]["dtype"] == "fp16"
    assert (out / "colab-window.toml").is_file()
    assert (out / "jobs.json").is_file()
    assert (out / "run_backprop_shard.py").is_file()

    # Run generated worker locally on CPU for both shards ($0.00) and verify deterministic merge
    shards_root = out / "shards"
    for idx in range(2):
        sd = shards_root / f"shard_{idx}" / "outputs"
        sd.mkdir(parents=True)
        env = dict(os.environ)
        env["COLAB_SHARD_INDEX"] = str(idx)
        env["COLAB_SHARD_TOTAL"] = "2"
        env["COLAB_SHARD_DTYPE"] = "fp16"
        proc = subprocess.run(
            [
                sys.executable,
                str(out / "run_backprop_shard.py"),
                "--jobs",
                str(out / "jobs.json"),
                "--out",
                str(sd / "shard_output.jsonl"),
                "--local-cpu",
            ],
            cwd=str(sd),
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr

    merged = colab.merge_colab_shard_outputs(shards_root, out / "merged.jsonl")
    assert merged["ok"] is True
    assert merged["shards_merged"] == 2
    assert merged["rows_written"] == 4
    rows = [json.loads(line) for line in (out / "merged.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [r["id"] for r in rows] == ["seed_42", "seed_43", "seed_44", "seed_45"]


def test_merge_colab_shard_outputs_edge_cases(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        colab.merge_colab_shard_outputs(tmp_path / "missing", tmp_path / "out.jsonl")

    root = tmp_path / "shards"
    root.mkdir()
    with pytest.raises(ValueError, match="Invalid relative"):
        colab.merge_colab_shard_outputs(root, tmp_path / "out.jsonl", output_rel="../escape.jsonl")
    with pytest.raises(ValueError, match="No shard_"):
        colab.merge_colab_shard_outputs(root, tmp_path / "out.jsonl")

    s0 = root / "shard_0"
    s0.mkdir()
    (s0 / "shard_output.jsonl").write_text(
        "\n"
        + json.dumps({"id": "seed_1", "status": "ok"}) + "\n"
        + json.dumps({"id": "seed_1", "status": "dup"}) + "\n"
        + json.dumps({"note": "no-id"}) + "\n",
        encoding="utf-8",
    )
    (root / "shard_1").mkdir()

    res = colab.merge_colab_shard_outputs(root, tmp_path / "merged.jsonl")
    assert res["ok"] is False
    assert res["missing_shards"] == ["shard_1"]
    assert res["rows_written"] == 2


def test_run_colab_shard_run_delegates_to_colab_runner(tmp_path: Path):
    out = tmp_path / "run-ws"
    colab.build_colab_train_workspace(out, model="Qwen/Qwen2.5-3B", dataset="local.jsonl", card="T4")

    with pytest.raises(FileNotFoundError):
        colab.run_colab_shard_run(out / "missing.toml", out / "shards")

    seen: list[list[str]] = []

    def fake_ok(cmd: list[str]) -> subprocess.CompletedProcess[str]:
        seen.append(cmd)
        return subprocess.CompletedProcess(cmd, 0, stdout='{"status":"dry_run_ok"}', stderr="")

    with pytest.raises(ValueError, match="mutually exclusive"):
        colab.run_colab_shard_run(out / "colab-window.toml", out / "shards", dry=True, local_cpu=True)

    res = colab.run_colab_shard_run(
        out / "colab-window.toml",
        out / "shards",
        shards=2,
        workers=2,
        card="T4",
        cap=4.0,
        max_rate=1.5,
        wall_s=1800,
        dry=True,
        resume=True,
        runner=fake_ok,
    )
    assert res["ok"] is True
    assert res["dtype"] == "fp16"
    assert seen and "colab_runner" in seen[0]
    assert "--spec" in seen[0] and "--out-dir" in seen[0] and "--dry" in seen[0] and "--resume" in seen[0] and "--wall-s" in seen[0]

    res_cpu = colab.run_colab_shard_run(
        out / "colab-window.toml",
        out / "shards",
        shards=2,
        workers=2,
        card="T4",
        cap=4.0,
        local_cpu=True,
        runner=fake_ok,
    )
    assert res_cpu["ok"] is True
    assert "--local-cpu" in seen[1]

    def fake_missing(cmd: list[str]) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="No module named colab_runner")

    with pytest.raises(RuntimeError, match="colab-runner>=0.4.0"):
        colab.run_colab_shard_run(out / "colab-window.toml", out / "shards", dry=True, runner=fake_missing)

    def fake_fail(cmd: list[str]) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(cmd, 2, stdout="", stderr="rate cap tripped")

    with pytest.raises(RuntimeError, match="rc=2"):
        colab.run_colab_shard_run(out / "colab-window.toml", out / "shards", dry=True, runner=fake_fail)

    with mock.patch("backpropagate.colab.subprocess.run", return_value=subprocess.CompletedProcess(["x"], 0, "ok", "")) as m_run:
        colab.run_colab_shard_run(out / "colab-window.toml", out / "shards", dry=True)
        m_run.assert_called_once()


def test_cli_colab_plan_run_and_merge(tmp_path: Path):
    out = tmp_path / "cli-bp"
    rc = cli.main([
        "colab", "plan",
        "--model", "Qwen/Qwen2.5-7B-Instruct",
        "--data", "dataset.jsonl",
        "--out", str(out),
        "--seeds", "1,2",
        "--card", "T4",
    ])
    assert rc == 0
    plan = json.loads((out / "shard_plan.json").read_text(encoding="utf-8"))
    assert plan["total_jobs"] == 2
    assert plan["workers"] == 2
    assert plan["training_defaults"]["fp16"] is True

    fake_proc = subprocess.CompletedProcess(["python"], 0, stdout='{"status":"dry_run_ok"}', stderr="")
    with mock.patch("backpropagate.colab.subprocess.run", return_value=fake_proc):
        rc_run = cli.main(["colab", "run", "--out", str(out), "--dry"])
    assert rc_run == 0

    for idx in range(2):
        sd = out / "shards" / f"shard_{idx}" / "outputs"
        sd.mkdir(parents=True)
        (sd / "shard_output.jsonl").write_text(
            json.dumps({"id": f"seed_{idx + 1}", "status": "dry_ok"}) + "\n",
            encoding="utf-8",
        )
    rc2 = cli.main(["colab", "merge", "--out", str(out)])
    assert rc2 == 0
    merged_rows = [
        json.loads(line)
        for line in (out / "merged_shards.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert [r["id"] for r in merged_rows] == ["seed_1", "seed_2"]
