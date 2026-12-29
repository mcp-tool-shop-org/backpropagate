"""WS06 [45dff4ad] — CheckpointManager and promote-recovery containment tests."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from backpropagate.checkpoints import (
    CheckpointManager,
    CheckpointPolicy,
    recover_interrupted_promote,
)


def _seed_victim(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    marker = path / "victim.txt"
    marker.write_text("DO NOT DELETE", encoding="utf-8")
    return marker


class TestCheckpointManagerContainment:
    def test_prune_refuses_path_outside_checkpoint_dir(self, tmp_path: Path):
        ckpt_dir = tmp_path / "ckpts"
        ckpt_dir.mkdir()
        outside = tmp_path / "outside_dir"
        victim = _seed_victim(outside)
        inside_keep = ckpt_dir / "run_1"
        inside_keep.mkdir()

        manifest = ckpt_dir / CheckpointManager.MANIFEST_FILE
        manifest.write_text(
            json.dumps(
                {
                    "version": CheckpointManager.CURRENT_MANIFEST_VERSION,
                    "checkpoints": [
                        {"run_index": 0, "path": str(outside), "validation_loss": 9.0, "size_bytes": 100},
                        {"run_index": 1, "path": str(inside_keep), "validation_loss": 0.1, "is_final": True, "size_bytes": 100},
                    ],
                }
            ),
            encoding="utf-8",
        )

        mgr = CheckpointManager(
            str(ckpt_dir),
            CheckpointPolicy(keep_best_n=1, keep_final=True, max_total=1, auto_prune=False),
        )
        mgr.prune()

        assert victim.exists(), "outside victim file must never be deleted by prune()"
        assert victim.read_text(encoding="utf-8") == "DO NOT DELETE"
        assert all(cp.path != str(outside) for cp in mgr.list_checkpoints())

    def test_prune_refuses_traversal_and_checkpoint_dir_itself(self, tmp_path: Path):
        ckpt_dir = tmp_path / "ckpts"
        ckpt_dir.mkdir()
        outside = tmp_path / "escape_dir"
        victim = _seed_victim(outside)
        traversal = str(ckpt_dir / ".." / "escape_dir")
        inside_keep = ckpt_dir / "run_1"
        inside_keep.mkdir()

        manifest = ckpt_dir / CheckpointManager.MANIFEST_FILE
        manifest.write_text(
            json.dumps(
                {
                    "version": CheckpointManager.CURRENT_MANIFEST_VERSION,
                    "checkpoints": [
                        {"run_index": 0, "path": traversal, "validation_loss": 9.0, "size_bytes": 100},
                        {"run_index": 1, "path": str(ckpt_dir), "validation_loss": 8.0, "size_bytes": 100},
                        {"run_index": 2, "path": str(inside_keep), "validation_loss": 0.1, "is_final": True, "size_bytes": 100},
                    ],
                }
            ),
            encoding="utf-8",
        )

        mgr = CheckpointManager(
            str(ckpt_dir),
            CheckpointPolicy(keep_best_n=1, keep_final=True, max_total=1, auto_prune=False),
        )
        mgr.prune()

        assert victim.exists()
        assert ckpt_dir.exists()
        assert inside_keep.exists()

    def test_force_prune_refuses_path_outside_checkpoint_dir(self, tmp_path: Path):
        ckpt_dir = tmp_path / "ckpts"
        ckpt_dir.mkdir()
        outside = tmp_path / "outside_force"
        victim = _seed_victim(outside)
        inside_keep = ckpt_dir / "run_1"
        inside_keep.mkdir()

        manifest = ckpt_dir / CheckpointManager.MANIFEST_FILE
        manifest.write_text(
            json.dumps(
                {
                    "version": CheckpointManager.CURRENT_MANIFEST_VERSION,
                    "checkpoints": [
                        {"run_index": 0, "path": str(outside), "validation_loss": 9.0, "size_bytes": 10**9},
                        {"run_index": 1, "path": str(inside_keep), "validation_loss": 0.1, "is_final": True, "size_bytes": 100},
                    ],
                }
            ),
            encoding="utf-8",
        )

        mgr = CheckpointManager(
            str(ckpt_dir),
            CheckpointPolicy(keep_best_n=1, keep_final=True, auto_prune=False),
        )
        mgr.force_prune_to_size(0.0)

        assert victim.exists(), "outside victim file must never be deleted by force_prune_to_size()"
        assert all(cp.path != str(outside) for cp in mgr.list_checkpoints())

    def test_prune_refuses_symlink_checkpoint(self, tmp_path: Path):
        ckpt_dir = tmp_path / "ckpts"
        ckpt_dir.mkdir()
        outside = tmp_path / "symlink_target"
        victim = _seed_victim(outside)
        link = ckpt_dir / "run_link"
        try:
            os.symlink(outside, link, target_is_directory=True)
        except OSError:
            pytest.skip("symlinks not permitted in this environment")

        inside_keep = ckpt_dir / "run_keep"
        inside_keep.mkdir()
        manifest = ckpt_dir / CheckpointManager.MANIFEST_FILE
        manifest.write_text(
            json.dumps(
                {
                    "version": CheckpointManager.CURRENT_MANIFEST_VERSION,
                    "checkpoints": [
                        {"run_index": 0, "path": str(link), "validation_loss": 9.0, "size_bytes": 100},
                        {"run_index": 1, "path": str(inside_keep), "validation_loss": 0.1, "is_final": True, "size_bytes": 100},
                    ],
                }
            ),
            encoding="utf-8",
        )

        mgr = CheckpointManager(
            str(ckpt_dir),
            CheckpointPolicy(keep_best_n=1, keep_final=True, max_total=1, auto_prune=False),
        )
        mgr.prune()

        assert victim.exists()
        assert link.is_symlink()


class TestPromoteRecoveryContainment:
    @pytest.mark.parametrize(
        "bad_name",
        [
            "../victim.txt",
            "..\\victim.txt",
            "sub/victim.txt",
            "sub\\victim.txt",
            ".",
            "..",
            "",
            "/etc/passwd",
        ],
    )
    def test_recover_rejects_traversal_journal_entry_names(self, tmp_path: Path, bad_name: str):
        target = tmp_path / "out"
        target.mkdir()
        victim = tmp_path / "victim.txt"
        victim.write_text("KEEP ME", encoding="utf-8")
        backup = tmp_path / "out.backup"
        backup.mkdir()
        journal = tmp_path / "out.backup.json"
        journal.write_text(
            json.dumps({"entries": [{"name": bad_name, "had_prior": False}]}),
            encoding="utf-8",
        )

        recover_interrupted_promote(target)

        assert victim.exists(), f"journal entry {bad_name!r} deleted outside target"
        assert victim.read_text(encoding="utf-8") == "KEEP ME"
        assert journal.exists(), "invalid journal must remain unresolved on disk"

    def test_recover_rejects_symlink_journal_entry(self, tmp_path: Path):
        target = tmp_path / "out"
        target.mkdir()
        outside = tmp_path / "outside_dir"
        victim = _seed_victim(outside)
        backup = tmp_path / "out.backup"
        backup.mkdir()
        link = target / "evil"
        try:
            os.symlink(outside, link, target_is_directory=True)
        except OSError:
            pytest.skip("symlinks not permitted in this environment")

        journal = tmp_path / "out.backup.json"
        journal.write_text(
            json.dumps({"entries": [{"name": "evil", "had_prior": False}]}),
            encoding="utf-8",
        )

        recover_interrupted_promote(target)

        assert victim.exists()
        assert link.is_symlink()
        assert journal.exists()

    def test_recover_rejects_symlink_target_or_backup(self, tmp_path: Path):
        real_outside = tmp_path / "real_outside"
        victim = _seed_victim(real_outside)
        backup = tmp_path / "out.backup"
        target = tmp_path / "out"
        target.mkdir()
        try:
            os.symlink(real_outside, backup, target_is_directory=True)
        except OSError:
            pytest.skip("symlinks not permitted in this environment")

        recover_interrupted_promote(target)

        assert victim.exists(), "symlinked backup dir must never be rmtree'd"
