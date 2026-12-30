"""
Checkpoint Management for Multi-Run Training
=============================================

Phase 5.3: Smart checkpoint pruning to manage disk space while preserving
the most valuable checkpoints.

Features:
- Keep best N checkpoints by validation loss
- Always preserve final checkpoint
- Optionally keep run boundary checkpoints
- Automatic cleanup after each run
- Manifest tracking with metadata

Usage:
    from backpropagate.checkpoints import CheckpointManager, CheckpointPolicy

    policy = CheckpointPolicy(keep_best_n=3, keep_final=True)
    manager = CheckpointManager(checkpoint_dir, policy)

    # After each run
    manager.register(run_idx, checkpoint_path, val_loss=0.5)
    manager.prune()  # Automatically removes low-value checkpoints

    # Get stats
    print(manager.get_stats())  # Total size, count, best checkpoint
"""

import contextlib
import fnmatch
import json
import logging
import os
import shutil
from collections.abc import Callable, Iterator
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

# BACKEND-F-012 (Wave 6a): cross-platform advisory file locking around
# RunHistoryManager mutators. ``filelock`` is a transitive dep via every
# core dep (huggingface_hub, datasets, torch, transformers all require
# it); it is also added explicitly in pyproject.toml core deps so the
# import is guaranteed regardless of upstream pin shifts. The fallback
# below preserves the lock-less behavior if a future stripped install
# drops ``filelock`` from the env — load-bearing for the no-op upgrade
# path (existing single-operator-per-output_dir setups keep working).
try:
    from filelock import FileLock
    from filelock import Timeout as FileLockTimeout

    _FILELOCK_AVAILABLE = True
except ImportError:  # pragma: no cover — exercised only in stripped installs
    FileLock = None  # type: ignore[assignment, misc]
    FileLockTimeout = TimeoutError  # type: ignore[assignment, misc]
    _FILELOCK_AVAILABLE = False

logger = logging.getLogger(__name__)

__all__ = [
    "CheckpointPolicy",
    "CheckpointInfo",
    "CheckpointStats",
    "CheckpointManager",
    "RunHistoryManager",
    "HF_SAVE_ARTIFACT_PATTERNS",
    "promote_partial_dir",
    "recover_interrupted_promote",
]


# =============================================================================
# DATA CLASSES
# =============================================================================

@dataclass
class CheckpointPolicy:
    """
    Policy for checkpoint retention and pruning.

    Attributes:
        keep_best_n: Keep the N checkpoints with lowest validation loss
        keep_final: Always keep the most recent checkpoint
        keep_run_boundaries: Keep the first checkpoint of each run
        max_total: Hard limit on total checkpoints (0 = unlimited)
        min_improvement: Only keep if loss improved by at least this much
        auto_prune: Automatically prune after each registration
    """
    keep_best_n: int = 3
    keep_final: bool = True
    keep_run_boundaries: bool = False
    max_total: int = 10
    min_improvement: float = 0.0
    auto_prune: bool = True


@dataclass
class CheckpointInfo:
    """
    Metadata for a single checkpoint.

    Attributes:
        run_index: Which run this checkpoint is from
        path: Path to the checkpoint directory/file
        validation_loss: Validation loss at this checkpoint (lower = better)
        training_loss: Training loss at this checkpoint
        timestamp: When the checkpoint was created
        is_run_boundary: True if this is the first checkpoint of a run
        is_final: True if this is the most recent checkpoint
        size_bytes: Size of the checkpoint in bytes
        protected: If True, this checkpoint won't be pruned
        run_id: Optional correlation token (B-001) so manifest entries can
            be grepped by the same identifier used in log lines + SLAO
            merge_history.json.
    """
    run_index: int
    path: str
    validation_loss: float | None = None
    training_loss: float | None = None
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())
    is_run_boundary: bool = False
    is_final: bool = False
    size_bytes: int = 0
    protected: bool = False
    run_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CheckpointInfo":
        # Forward-compat: tolerate unknown keys from newer manifests by
        # filtering down to the dataclass fields we know about.
        known = {f.name for f in cls.__dataclass_fields__.values()}  # type: ignore[attr-defined]
        return cls(**{k: v for k, v in data.items() if k in known})


@dataclass
class CheckpointStats:
    """
    Statistics about managed checkpoints.

    Attributes:
        total_count: Number of checkpoints
        total_size_bytes: Total size in bytes
        total_size_gb: Total size in gigabytes
        best_checkpoint: Info about the best checkpoint (lowest val loss)
        oldest_checkpoint: Info about the oldest checkpoint
        newest_checkpoint: Info about the newest checkpoint
        protected_count: Number of protected checkpoints
        prunable_count: Number of checkpoints that can be pruned
    """
    total_count: int = 0
    total_size_bytes: int = 0
    total_size_gb: float = 0.0
    best_checkpoint: CheckpointInfo | None = None
    oldest_checkpoint: CheckpointInfo | None = None
    newest_checkpoint: CheckpointInfo | None = None
    protected_count: int = 0
    prunable_count: int = 0

    def summary(self) -> str:
        """Get a human-readable summary."""
        lines = [
            f"Checkpoints: {self.total_count} ({self.total_size_gb:.2f} GB)",
            f"Protected: {self.protected_count}, Prunable: {self.prunable_count}",
        ]
        if self.best_checkpoint and self.best_checkpoint.validation_loss is not None:
            lines.append(f"Best: Run {self.best_checkpoint.run_index} (val_loss={self.best_checkpoint.validation_loss:.4f})")
        return "\n".join(lines)


# =============================================================================
# CHECKPOINT MANAGER
# =============================================================================

class CheckpointManager:
    """
    Manages checkpoints with smart pruning based on validation loss.

    The manager maintains a manifest file (manifest.json) in the checkpoint
    directory that tracks all checkpoints and their metadata.
    """

    MANIFEST_FILE = "manifest.json"

    # Stage C amend BACKEND-B-003: schema version anchor for the manifest.
    # Bump on incompatible changes (e.g. field rename or semantic shift);
    # leave at "1.0" for additive fields (those are forward-compat via
    # ``CheckpointInfo.from_dict``'s unknown-key filter). v1.4 may build a
    # real migrator; v1.3 just fails-loud-but-keeps-going on mismatch.
    CURRENT_MANIFEST_VERSION = "1.0"

    # v1.4 BACKEND-F-004 (Wave 6b features): cross-platform advisory file
    # locking around _save_manifest, mirroring the RunHistoryManager
    # BACKEND-F-012 pattern. Two operators running ``backprop multi-run``
    # against the same checkpoint_dir race on manifest.json: both load →
    # both mutate → both save, last writer wins, the earlier writer's
    # registration is silently discarded AND under unlucky timing the
    # on-disk JSON ends up truncated mid-write because two json.dump calls
    # interleave on the same .tmp file. The lock serializes the
    # load+mutate+save cycle. 30s ceiling — the per-mutation critical
    # section is sub-millisecond in practice; anything approaching the
    # floor signals a stuck holder and the operator should triage rather
    # than wait quietly.
    DEFAULT_LOCK_TIMEOUT_SECONDS: float = 30.0

    def __init__(
        self,
        checkpoint_dir: str,
        policy: CheckpointPolicy | None = None,
        lock_timeout_seconds: float | None = None,
    ):
        """
        Initialize the checkpoint manager.

        Args:
            checkpoint_dir: Directory where checkpoints are stored
            policy: Retention policy (uses defaults if not provided)
            lock_timeout_seconds: BACKEND-F-004 (v1.4 Wave 6b) — maximum
                wait for the cross-platform ``filelock`` advisory lock
                around ``_save_manifest`` writes. Mirrors the
                BACKEND-F-012 RunHistoryManager pattern. Defaults to
                :attr:`DEFAULT_LOCK_TIMEOUT_SECONDS` (30s). Pass 0 to
                disable the timeout (block forever) — useful for
                orchestrators that prefer queuing over failing fast. On
                timeout the helper logs a structured error and proceeds
                without serialization rather than failing the save (the
                manifest is best-effort observability metadata; the
                on-disk PEFT directories are the load-bearing artifact).
        """
        self.checkpoint_dir = Path(checkpoint_dir)
        self.policy = policy or CheckpointPolicy()
        self._checkpoints: list[CheckpointInfo] = []
        self._manifest_path = self.checkpoint_dir / self.MANIFEST_FILE
        # v1.4 BACKEND-F-004 (Wave 6b features): lock-file sibling of the
        # manifest. ``.lock`` suffix follows the ``filelock`` convention
        # and lets housekeeping tooling distinguish lock files from
        # source-of-truth JSON.
        self._lock_path = self.checkpoint_dir / f"{self.MANIFEST_FILE}.lock"
        self._lock_timeout_seconds = (
            self.DEFAULT_LOCK_TIMEOUT_SECONDS
            if lock_timeout_seconds is None
            else float(lock_timeout_seconds)
        )

        # Create directory if needed
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

        # Load existing manifest
        self._load_manifest()

    @contextlib.contextmanager
    def _locked_manifest_write(self, operation: str) -> Iterator[bool]:
        """v1.4 BACKEND-F-004 (Wave 6b features): cross-platform file lock
        around the load+mutate+save cycle for the manifest.

        Mirrors :meth:`RunHistoryManager._locked_mutate` (Wave 6a
        BACKEND-F-012). Yields True when the lock was acquired (caller
        proceeds with the critical section); yields False when
        acquisition timed out OR ``filelock`` is unavailable in a
        stripped install. False does NOT block the write — the caller
        proceeds without serialization, preserving the prior behavior.

        Args:
            operation: Short tag for the log line on timeout
                (e.g. "register", "prune", "force_prune").
        """
        if not _FILELOCK_AVAILABLE or FileLock is None:
            # Degraded fallback: stripped install with no filelock. Log at
            # DEBUG (matches the RunHistoryManager pattern) and proceed
            # without serialization.
            logger.debug(
                f"CheckpointManager._locked_manifest_write({operation}): "
                f"filelock unavailable; proceeding without cross-process "
                f"serialization. Concurrent writes from a second process "
                f"may race."
            )
            yield True
            return

        effective_timeout = self._lock_timeout_seconds
        if effective_timeout <= 0:
            effective_timeout = -1

        lock = FileLock(str(self._lock_path), timeout=effective_timeout)
        try:
            with lock:
                yield True
        except FileLockTimeout:
            logger.error(
                f"CheckpointManager._locked_manifest_write({operation}): "
                f"lock acquisition timed out after "
                f"{self._lock_timeout_seconds:.1f}s on {self._lock_path!s}. "
                f"A concurrent writer is either still holding the lock "
                f"(legitimate contention) or crashed mid-critical-section "
                f"(stuck lock). If you have verified no live process is "
                f"writing to {self._manifest_path!s}, manually removing "
                f"{self._lock_path!s} will clear the stuck holder. "
                f"Proceeding WITHOUT serialization (manifest save is "
                f"best-effort observability metadata; on-disk PEFT "
                f"directories are unaffected)."
            )
            # Proceed without the lock — manifest save is best-effort and
            # operator's PEFT dirs are the load-bearing artifact.
            yield False

    def _load_manifest(self) -> None:
        """Load checkpoint manifest from disk.

        Stage C amend BACKEND-B-003: validate the on-disk ``version`` field
        against :attr:`CURRENT_MANIFEST_VERSION` and WARN on mismatch.
        ``CheckpointInfo.from_dict`` already discards unknown keys
        (forward-compat for additive schema changes); the version check
        adds backward-compat fail-loud-but-keep-going semantics. v1.4 will
        ship a real migrator. Missing version (pre-v1.0 manifests) defaults
        to "0.0" and surfaces the warn line so operators correlate
        post-resume behavior with schema age.
        """
        if self._manifest_path.exists():
            try:
                with open(self._manifest_path) as f:
                    data = json.load(f)
                disk_version = str(data.get("version") or "0.0")
                if disk_version != self.CURRENT_MANIFEST_VERSION:
                    logger.warning(
                        f"Checkpoint manifest on disk has "
                        f"version={disk_version!r} but this build expects "
                        f"{self.CURRENT_MANIFEST_VERSION!r}. Unknown fields "
                        f"will be discarded by CheckpointInfo.from_dict; "
                        f"missing fields fall back to defaults. v1.4 will "
                        f"ship a real migrator for older formats."
                    )
                self._checkpoints = [
                    CheckpointInfo.from_dict(c) for c in data.get("checkpoints", [])
                ]
                logger.debug(f"Loaded {len(self._checkpoints)} checkpoints from manifest")
            except Exception as e:
                logger.warning(f"Failed to load manifest: {e}")
                self._checkpoints = []
        else:
            self._checkpoints = []

    def _save_manifest(self) -> bool:
        """Save checkpoint manifest to disk.

        Stage C BACKEND-B-006: writes are atomic. We write to a sibling
        ``.tmp`` file, fsync it, then ``os.replace`` into place. ``os.replace``
        is atomic on POSIX *and* on NTFS (Windows) — see the contract on
        https://docs.python.org/3/library/os.html#os.replace. If the process
        is killed between the open and the replace, the on-disk
        ``manifest.json`` remains the prior healthy version instead of a
        truncated JSON that ``_load_manifest`` would silently reset.

        The manifest is the **index** of every checkpoint on disk. Losing it
        because of a mid-write crash (SIGKILL, power loss, OOM-killer) causes
        the entire session's checkpoint metadata to vanish — the .pt files
        remain but the manager forgets they exist. This contract closes that
        gap.

        Returns:
            True if saved successfully, False on failure.
        """
        tmp_path = self._manifest_path.with_suffix(
            self._manifest_path.suffix + ".tmp"
        )
        try:
            data = {
                # Stage C amend CORE-B-006: source the version from the
                # single constant instead of a duplicated literal so the
                # write side can never drift from the read-side check in
                # _load_manifest (which compares against
                # CURRENT_MANIFEST_VERSION). Bumping the constant now
                # propagates to both surfaces automatically.
                "version": self.CURRENT_MANIFEST_VERSION,
                "updated": datetime.now().isoformat(),
                "policy": asdict(self.policy),
                "checkpoints": [c.to_dict() for c in self._checkpoints],
            }
            with open(tmp_path, "w") as f:
                json.dump(data, f, indent=2)
                f.flush()
                try:
                    os.fsync(f.fileno())
                except OSError as fsync_err:
                    # fsync is unsupported on some filesystems / streams (rare
                    # on real disks). The atomic-replace below still preserves
                    # the prior good manifest if a crash interrupts us — we
                    # just lose the "survive a power loss after fsync" promise.
                    logger.debug(
                        f"fsync skipped (filesystem unsupported): {fsync_err}"
                    )
            os.replace(tmp_path, self._manifest_path)
            logger.debug(f"Saved manifest with {len(self._checkpoints)} checkpoints")
            return True
        except Exception as e:
            # Stage C humanization: name what the failure does and does
            # not affect. The manifest is best-effort metadata; the
            # on-disk checkpoints themselves (PEFT directories) are
            # unaffected. Operator next-step is to verify free disk
            # space + write permission on checkpoint_dir.
            logger.error(
                "Failed to save checkpoint manifest at %s: %s. "
                "On-disk checkpoint directories are unaffected; only the "
                "resume-candidate index is missing. Verify free disk "
                "space and write permission on %s, then run the next "
                "save to re-populate the manifest.",
                self._manifest_path,
                e,
                self._manifest_path.parent,
            )
            # Best-effort cleanup of the temp file so the dir stays tidy.
            try:
                if tmp_path.exists():
                    tmp_path.unlink()
            except OSError:
                pass
            return False

    def _resolve_contained_checkpoint_path(self, raw_path: str | Path) -> Path | None:
        """Return canonical path only if strictly inside ``checkpoint_dir`` and not a symlink."""
        try:
            candidate = Path(raw_path)
            if candidate.is_symlink():
                return None
            base = self.checkpoint_dir.resolve(strict=False)
            resolved = candidate.resolve(strict=False)
            if resolved == base or not resolved.is_relative_to(base):
                return None
            return resolved
        except (OSError, ValueError, RuntimeError):
            return None

    def _delete_contained_checkpoint_path(self, raw_path: str | Path, *, ignore_errors: bool = False) -> bool:
        """Delete a checkpoint path only when strictly contained within ``checkpoint_dir``.

        Returns True if the path was validated as contained (deleted or absent),
        False if deletion was refused due to path traversal or symlink escape.
        """
        safe_path = self._resolve_contained_checkpoint_path(raw_path)
        if safe_path is None:
            logger.error(
                "Refusing to delete checkpoint path outside checkpoint_dir (%s) or symlink: %s",
                self.checkpoint_dir,
                raw_path,
            )
            return False
        if safe_path.exists():
            if safe_path.is_dir():
                shutil.rmtree(safe_path, ignore_errors=ignore_errors)
            else:
                safe_path.unlink(missing_ok=ignore_errors)
        return True

    def _get_checkpoint_size(self, path: str) -> int:
        """Get total size of a checkpoint directory/file in bytes."""
        checkpoint_path = Path(path)
        if not checkpoint_path.exists():
            return 0

        if checkpoint_path.is_file():
            return checkpoint_path.stat().st_size

        # Directory - sum all files
        total = 0
        for f in checkpoint_path.rglob("*"):
            if f.is_file():
                total += f.stat().st_size
        return total

    def find_latest_for_run_id(self, run_id: str) -> CheckpointInfo | None:
        """F-002: return the most recent checkpoint tagged with ``run_id``.

        Used by the resume path: the on-disk run-history entry's run_id
        is the same correlation token written into the checkpoint
        manifest (B-001), so we can recover the last good checkpoint for
        a crashed multi-run by grepping the manifest.

        Returns ``None`` when no matching checkpoint is found.
        """
        matched = [cp for cp in self._checkpoints if cp.run_id == run_id]
        if not matched:
            return None
        # Highest run_index → most recent.
        return max(matched, key=lambda cp: cp.run_index)

    def register(
        self,
        run_index: int,
        checkpoint_path: str,
        validation_loss: float | None = None,
        training_loss: float | None = None,
        is_run_boundary: bool = False,
        protected: bool = False,
        run_id: str | None = None,
    ) -> CheckpointInfo:
        """
        Register a new checkpoint.

        Args:
            run_index: Which run this checkpoint is from
            checkpoint_path: Path to the checkpoint
            validation_loss: Validation loss (used for ranking)
            training_loss: Training loss
            is_run_boundary: True if this is the start of a new run
            protected: If True, this checkpoint won't be pruned
            run_id: Optional correlation token (B-001) persisted on the
                manifest entry so triage can grep one identifier across logs
                + checkpoints + SLAO history.

        Returns:
            CheckpointInfo for the registered checkpoint
        """
        # Create new checkpoint info. The size probe touches the filesystem
        # but not the manifest, so it is safe to compute outside the lock.
        size = self._get_checkpoint_size(checkpoint_path)
        info = CheckpointInfo(
            run_index=run_index,
            path=checkpoint_path,
            validation_loss=validation_loss,
            training_loss=training_loss,
            is_run_boundary=is_run_boundary,
            is_final=True,  # This is now the latest
            size_bytes=size,
            protected=protected,
            run_id=run_id,
        )

        # v1.4 BACKEND-F-004 (Wave 6b features) + TRAINER-A-002: cross-process
        # lock around the FULL load+mutate+save cycle. Mirrors
        # RunHistoryManager._locked_mutate (BACKEND-F-012). Re-reading the
        # manifest INSIDE the lock is load-bearing: a sibling process may
        # have appended entries since this manager loaded its snapshot at
        # construction, and saving our stale in-memory list would silently
        # drop the sibling's registrations (the lost-update race the
        # manifest docstring at lines 191-202 calls out). The append +
        # mark-not-final mutation is applied against the fresh state.
        with self._locked_manifest_write("register") as locked:
            if locked:
                # Refresh self._checkpoints from disk so a concurrent
                # writer's entries are preserved through our save.
                self._load_manifest()
            # Mark all existing checkpoints (merged with the fresh disk
            # state when locked) as not final, then append the new one.
            for cp in self._checkpoints:
                cp.is_final = False
            self._checkpoints.append(info)
            try:
                if not self._save_manifest():
                    logger.warning(
                        "Manifest save failed after registering checkpoint — "
                        "in-memory state may diverge from disk"
                    )
            except Exception as e:
                logger.warning(f"Manifest save error after registering checkpoint: {e}")

        val_str = f"{validation_loss:.4f}" if validation_loss is not None else "N/A"
        logger.info(
            f"Registered checkpoint: run={run_index}, "
            f"val_loss={val_str}, "
            f"size={size / (1024**2):.1f} MB"
        )

        # Auto-prune if enabled
        if self.policy.auto_prune:
            self.prune()

        return info

    def _best_n_by_val_loss(self) -> list[int]:
        """Return the ``id()``s of the top-``keep_best_n`` checkpoints by
        validation loss, ranked low-loss-first, ordered.

        TRAINER-A-005: ranking is by CHECKPOINT IDENTITY, not by loss-VALUE
        membership. Pre-fix both retention sites did
        ``sorted_losses.index(cp.validation_loss)`` to get a rank — but
        ``list.index`` returns the FIRST occurrence's position for EVERY tied
        checkpoint, so N checkpoints sharing the best loss all resolved to
        rank 0 and all survived a ``keep_best_n=1`` policy (silent over-keep,
        unbounded under heavy ties). Ranking distinct ``CheckpointInfo``
        objects with a deterministic, identity-stable sort key
        ``(validation_loss, run_index, timestamp)`` makes "top N" mean exactly
        N entries even when their losses tie.

        The returned list is ordered best-first; a caller's rank is the index
        of its ``id()`` in the list. Returns ``[]`` when no checkpoint carries
        a validation loss.
        """
        scored = [c for c in self._checkpoints if c.validation_loss is not None]
        # Deterministic total order: primary loss (lower better), then
        # run_index, then timestamp — all identity-stable so ties resolve the
        # same way on every call within a process.
        scored.sort(
            key=lambda c: (c.validation_loss, c.run_index, c.timestamp)
        )
        keep_n = max(0, self.policy.keep_best_n)
        return [id(c) for c in scored[:keep_n]]

    def _score_checkpoint(self, cp: CheckpointInfo) -> float:
        """
        Score a checkpoint for retention (higher = more likely to keep).

        Returns:
            Score value (higher = more valuable)
        """
        score = 0.0

        # Protected checkpoints get infinite score
        if cp.protected:
            return float('inf')

        # Final checkpoint bonus
        if cp.is_final and self.policy.keep_final:
            score += 1000.0

        # Run boundary bonus
        if cp.is_run_boundary and self.policy.keep_run_boundaries:
            score += 500.0

        # Validation loss scoring (lower loss = higher score)
        # TRAINER-A-005: rank by identity (see _best_n_by_val_loss) so tied
        # losses don't all collapse to rank 0 and over-score.
        if cp.validation_loss is not None:
            best_ids = self._best_n_by_val_loss()
            try:
                rank = best_ids.index(id(cp))
            except ValueError:
                rank = -1  # not in the top-N keep set
            if 0 <= rank < self.policy.keep_best_n:
                score += 100.0 * (self.policy.keep_best_n - rank)

        return score

    def _get_prunable_checkpoints(self) -> list[CheckpointInfo]:
        """Get list of checkpoints that can be pruned."""
        # TRAINER-A-005: compute the top-N keep set ONCE by identity so tied
        # validation losses keep exactly keep_best_n checkpoints (pre-fix the
        # per-cp ``all_losses.index(cp.validation_loss)`` returned rank 0 for
        # every checkpoint tied at the best loss, so all of them were spared).
        best_ids = set(self._best_n_by_val_loss())
        prunable = []
        for cp in self._checkpoints:
            if cp.protected:
                continue
            if cp.is_final and self.policy.keep_final:
                continue
            if cp.is_run_boundary and self.policy.keep_run_boundaries:
                continue

            # Check if in top N by validation loss (identity membership).
            if cp.validation_loss is not None and id(cp) in best_ids:
                continue  # In top N, don't prune

            prunable.append(cp)

        return prunable

    def _compute_prune_plan(self) -> list[CheckpointInfo]:
        """Score the current ``self._checkpoints`` and return the prune list.

        Pure read over the in-memory list — callers run it INSIDE the
        manifest lock (after a re-read) so the plan reflects current
        on-disk state, not a stale snapshot.
        """
        scored = [(self._score_checkpoint(cp), cp) for cp in self._checkpoints]
        scored.sort(key=lambda x: x[0], reverse=True)  # Highest scores first

        to_keep: list[CheckpointInfo] = []
        to_prune: list[CheckpointInfo] = []

        for score, cp in scored:
            # Always keep protected
            if cp.protected:
                to_keep.append(cp)
                continue

            # Check max_total limit
            if self.policy.max_total > 0 and len(to_keep) >= self.policy.max_total:
                to_prune.append(cp)
                continue

            # Keep if score is positive (has some value)
            if score > 0:
                to_keep.append(cp)
            else:
                to_prune.append(cp)

        return to_prune

    def prune(self, dry_run: bool = False) -> list[CheckpointInfo]:
        """
        Prune checkpoints according to policy.

        Args:
            dry_run: If True, don't actually delete, just return what would be pruned

        Returns:
            List of checkpoints that were (or would be) pruned
        """
        # TRAINER-A-002: the score → delete → save cycle runs INSIDE the
        # cross-process lock, after a fresh manifest re-read. Pre-fix, the
        # plan was computed against the stale construction-time snapshot and
        # only ``_save_manifest`` was locked, so a concurrent register from a
        # sibling process was silently dropped (lost-update race). Re-reading
        # under the lock means the prune decision — and the resulting save —
        # account for the sibling's entries.
        with self._locked_manifest_write("prune") as locked:
            if locked:
                self._load_manifest()

            to_prune = self._compute_prune_plan()

            if not to_prune:
                logger.debug("No checkpoints to prune")
                return []

            if dry_run:
                logger.info(f"Dry run: would prune {len(to_prune)} checkpoints")
                return to_prune

            # Actually delete
            pruned = []
            freed_bytes = 0

            for cp in to_prune:
                try:
                    if self._resolve_contained_checkpoint_path(cp.path) is None:
                        logger.error(
                            "Refusing to prune checkpoint path outside checkpoint_dir (%s) or symlink: %s. "
                            "Dropping the invalid manifest entry without deleting anything on disk.",
                            self.checkpoint_dir,
                            cp.path,
                        )
                        pruned.append(cp)
                        self._checkpoints.remove(cp)
                        continue
                    checkpoint_path = self._resolve_contained_checkpoint_path(cp.path)
                    if checkpoint_path is not None and checkpoint_path.exists():
                        if checkpoint_path.is_dir():
                            shutil.rmtree(checkpoint_path)
                        else:
                            checkpoint_path.unlink()
                        freed_bytes += cp.size_bytes
                        logger.info(f"Pruned checkpoint: run={cp.run_index}, freed={cp.size_bytes / (1024**2):.1f} MB")

                    pruned.append(cp)
                    self._checkpoints.remove(cp)

                except Exception as e:
                    # TRAINER-A-008: a partial rmtree (e.g. one weight file
                    # locked, the rest deleted) used to log here and LEAVE the
                    # manifest entry in place — so the manifest kept advertising
                    # a checkpoint whose directory is now half-deleted, and a
                    # later resume/load hit a cryptic "state_dict missing keys".
                    # Finish the teardown best-effort and DROP the entry so the
                    # corrupt dir is never offered as a resume/keep candidate.
                    logger.error(
                        f"Failed to prune checkpoint {cp.path}: {e}. The "
                        f"directory may be partially deleted; completing the "
                        f"delete best-effort and dropping the manifest entry so "
                        f"resume never selects a corrupt checkpoint."
                    )
                    try:
                        self._delete_contained_checkpoint_path(cp.path, ignore_errors=True)
                    except Exception as cleanup_err:  # nosec B110 — best-effort
                        logger.warning(
                            f"Best-effort cleanup of partially-pruned checkpoint "
                            f"{cp.path} also failed: {cleanup_err}. Dropping the "
                            f"manifest entry regardless."
                        )
                    if cp in self._checkpoints:
                        self._checkpoints.remove(cp)
                    if cp not in pruned:
                        pruned.append(cp)

            # Stage C amend CORE-B-004: the directories are already deleted
            # above. If the manifest save now fails, the on-disk manifest
            # still advertises the just-deleted checkpoints — orphan entries
            # that a future process (or a reload) will offer as resume/keep
            # candidates, then fail with a cryptic "state_dict missing keys"
            # when it tries to load a directory that isn't there. Recover by
            # reloading the on-disk manifest, dropping entries whose dirs no
            # longer exist (the orphans we just created), and re-saving once.
            # We're already inside the prune lock, so we run the orphan
            # cleanup inline rather than re-entering via cleanup_orphaned().
            save_failed = False
            try:
                if not self._save_manifest():
                    save_failed = True
            except Exception as e:
                save_failed = True
                logger.warning(f"Manifest save error after pruning: {e}")

            if save_failed:
                logger.warning(
                    "Manifest save failed after pruning; attempting "
                    "orphan-entry recovery so the on-disk manifest does not "
                    "keep advertising the deleted checkpoints."
                )
                try:
                    self._load_manifest()
                    orphaned = [
                        cp for cp in self._checkpoints
                        if not Path(cp.path).exists()
                    ]
                    for cp in orphaned:
                        self._checkpoints.remove(cp)
                    if not self._save_manifest():
                        logger.warning(
                            "Orphan-recovery manifest save also failed — the "
                            "on-disk manifest may list deleted checkpoints "
                            "until the next successful save. Run "
                            "CheckpointManager.cleanup_orphaned() (or any "
                            "save-triggering op) once write access to "
                            f"{self._manifest_path!s} is restored to purge "
                            "them; a resume that selects an orphaned entry "
                            "fails loud (missing directory) rather than "
                            "corrupting state."
                        )
                    else:
                        logger.info(
                            f"Orphan recovery removed {len(orphaned)} stale "
                            f"manifest entries after the prune save failure."
                        )
                except Exception as recover_err:
                    logger.warning(
                        f"Orphan-entry recovery after prune save failure "
                        f"raised: {recover_err}. The on-disk manifest may "
                        f"list deleted checkpoints until the next successful "
                        f"save."
                    )

        logger.info(
            f"Pruned {len(pruned)} checkpoints, "
            f"freed {freed_bytes / (1024**3):.2f} GB"
        )

        return pruned

    def get_best_checkpoint(self) -> CheckpointInfo | None:
        """Get the checkpoint with lowest validation loss."""
        valid = [cp for cp in self._checkpoints if cp.validation_loss is not None]
        if not valid:
            return None
        return min(valid, key=lambda x: x.validation_loss if x.validation_loss is not None else float('inf'))

    def get_final_checkpoint(self) -> CheckpointInfo | None:
        """Get the most recent checkpoint."""
        final = [cp for cp in self._checkpoints if cp.is_final]
        return final[0] if final else None

    def get_stats(self) -> CheckpointStats:
        """Get statistics about managed checkpoints."""
        if not self._checkpoints:
            return CheckpointStats()

        total_size = sum(cp.size_bytes for cp in self._checkpoints)
        prunable = self._get_prunable_checkpoints()
        protected = [cp for cp in self._checkpoints if cp.protected]

        # Sort by timestamp to find oldest/newest
        sorted_by_time = sorted(self._checkpoints, key=lambda x: x.timestamp)

        return CheckpointStats(
            total_count=len(self._checkpoints),
            total_size_bytes=total_size,
            total_size_gb=total_size / (1024**3),
            best_checkpoint=self.get_best_checkpoint(),
            oldest_checkpoint=sorted_by_time[0] if sorted_by_time else None,
            newest_checkpoint=sorted_by_time[-1] if sorted_by_time else None,
            protected_count=len(protected),
            prunable_count=len(prunable),
        )

    def list_checkpoints(self) -> list[CheckpointInfo]:
        """Get list of all registered checkpoints."""
        return list(self._checkpoints)

    def protect_checkpoint(self, run_index: int) -> bool:
        """
        Protect a checkpoint from pruning.

        Args:
            run_index: Run index of checkpoint to protect

        Returns:
            True if checkpoint was found and protected
        """
        # TRAINER-A-002: re-read inside the lock so flipping the protected
        # flag (and saving) doesn't clobber a sibling process's appended
        # entries. The match is resolved against the fresh on-disk state.
        with self._locked_manifest_write("protect_checkpoint") as locked:
            if locked:
                self._load_manifest()
            for cp in self._checkpoints:
                if cp.run_index == run_index:
                    cp.protected = True
                    try:
                        if not self._save_manifest():
                            logger.warning("Manifest save failed after protecting checkpoint")
                    except Exception as e:
                        logger.warning(f"Manifest save error after protecting checkpoint: {e}")
                    logger.info(f"Protected checkpoint: run={run_index}")
                    return True
        return False

    def unprotect_checkpoint(self, run_index: int) -> bool:
        """
        Remove protection from a checkpoint.

        Args:
            run_index: Run index of checkpoint to unprotect

        Returns:
            True if checkpoint was found and unprotected
        """
        # TRAINER-A-002: re-read inside the lock so flipping the protected
        # flag (and saving) doesn't clobber a sibling process's appended
        # entries. The match is resolved against the fresh on-disk state.
        with self._locked_manifest_write("unprotect_checkpoint") as locked:
            if locked:
                self._load_manifest()
            for cp in self._checkpoints:
                if cp.run_index == run_index:
                    cp.protected = False
                    try:
                        if not self._save_manifest():
                            logger.warning("Manifest save failed after unprotecting checkpoint")
                    except Exception as e:
                        logger.warning(f"Manifest save error after unprotecting checkpoint: {e}")
                    logger.info(f"Unprotected checkpoint: run={run_index}")
                    return True
        return False

    def cleanup_orphaned(self) -> int:
        """
        Remove checkpoints from manifest that no longer exist on disk.

        Returns:
            Number of orphaned entries removed
        """
        # TRAINER-A-002: re-read inside the lock so the orphan scan runs
        # against current on-disk state and the cleanup save doesn't clobber
        # a concurrent register's appended entries. Compute the orphan set
        # AFTER the re-read so a sibling's freshly-registered (still-on-disk)
        # checkpoint is never misclassified as orphaned.
        with self._locked_manifest_write("cleanup_orphaned") as locked:
            if locked:
                self._load_manifest()

            orphaned = [cp for cp in self._checkpoints if not Path(cp.path).exists()]
            for cp in orphaned:
                self._checkpoints.remove(cp)
                logger.info(f"Removed orphaned manifest entry: {cp.path}")

            if orphaned:
                try:
                    if not self._save_manifest():
                        logger.warning("Manifest save failed after cleaning orphaned entries")
                except Exception as e:
                    logger.warning(f"Manifest save error after cleaning orphaned entries: {e}")

        return len(orphaned)

    def force_prune_to_size(self, max_size_gb: float) -> list[CheckpointInfo]:
        """
        Force prune checkpoints until total size is under limit.

        The loop prunes the lowest-scored prunable checkpoint per iteration and
        stops as soon as the total size fits ``max_size_gb`` OR no prunable
        checkpoint remains. Protected checkpoints (``protected=True``), the
        final checkpoint when ``keep_final=True``, run-boundary checkpoints
        when ``keep_run_boundaries=True``, and the top-N by validation loss
        when ``keep_best_n > 0`` are all skipped — even under force prune. So
        an aggressive ``max_size_gb`` (e.g. 0.0) cannot delete the final
        checkpoint or otherwise violate the retention policy; the loop simply
        logs that it cannot prune further and exits cleanly.

        Args:
            max_size_gb: Maximum total size in gigabytes

        Returns:
            List of pruned checkpoints (may be smaller than needed if the
            remaining checkpoints are all protected by policy).
        """
        # Semantics verified during the v1.1.0 promotion swarm (Stage A) —
        # force_prune_to_size correctly delegates to _get_prunable_checkpoints,
        # which honors protected / keep_final / keep_run_boundaries / keep_best_n.
        # The previously-skipped tests/test_checkpoints.py::test_force_prune_to_size
        # passes against this implementation.
        max_bytes = max_size_gb * (1024**3)
        pruned: list[CheckpointInfo] = []
        max_iterations = 100

        # TRAINER-A-002: the whole prune loop + save runs INSIDE the
        # cross-process lock, after a fresh manifest re-read. Pre-fix the
        # loop ran against the stale construction-time snapshot and only the
        # trailing ``_save_manifest`` was locked, so a sibling process's
        # registration was silently dropped (lost-update race). Re-reading
        # under the lock means the size accounting + prune decisions + save
        # all reflect the sibling's entries.
        with self._locked_manifest_write("force_prune_to_size") as locked:
            if locked:
                self._load_manifest()

            for _iteration in range(max_iterations):
                total_size = sum(cp.size_bytes for cp in self._checkpoints)
                if total_size <= max_bytes:
                    break

                # Get lowest scored non-protected checkpoint
                prunable = self._get_prunable_checkpoints()
                if not prunable:
                    # Stage C humanization: name what's blocking the prune so
                    # the operator can decide whether to relax the policy or
                    # raise the size cap. The protected set is the union of
                    # keep_final + keep_run_boundaries + keep_best_n +
                    # explicitly-protected entries; pre-fix the operator had
                    # to read the source to know what "protected" meant.
                    logger.warning(
                        "Cannot prune further: all %d remaining checkpoints "
                        "are protected by CheckpointPolicy (keep_final=%s, "
                        "keep_run_boundaries=%s, keep_best_n=%d, plus any "
                        "explicitly-protected entries). Total size %.1f GB "
                        "exceeds max_size_gb=%.1f. Options: (1) raise "
                        "max_size_gb, (2) lower keep_best_n / disable "
                        "keep_run_boundaries in CheckpointPolicy, or (3) "
                        "manually unprotect specific checkpoints via "
                        "CheckpointManager.unprotect(<path>).",
                        len(self._checkpoints),
                        self.policy.keep_final,
                        self.policy.keep_run_boundaries,
                        self.policy.keep_best_n,
                        sum(cp.size_bytes for cp in self._checkpoints) / (1024**3),
                        max_size_gb,
                    )
                    break

                # Sort by score and prune lowest
                scored = [(self._score_checkpoint(cp), cp) for cp in prunable]
                scored.sort(key=lambda x: x[0])
                _, victim = scored[0]

                # Delete it
                try:
                    safe_victim = self._resolve_contained_checkpoint_path(victim.path)
                    if safe_victim is None:
                        logger.error(
                            "Refusing to force-prune checkpoint path outside checkpoint_dir (%s) or symlink: %s. "
                            "Dropping the invalid manifest entry without deleting anything on disk.",
                            self.checkpoint_dir,
                            victim.path,
                        )
                        pruned.append(victim)
                        self._checkpoints.remove(victim)
                        continue
                    if safe_victim.exists():
                        if safe_victim.is_dir():
                            shutil.rmtree(safe_victim)
                        else:
                            safe_victim.unlink()

                    pruned.append(victim)
                    self._checkpoints.remove(victim)
                    logger.info(f"Force-pruned: run={victim.run_index}, freed={victim.size_bytes / (1024**2):.1f} MB")

                except Exception as e:
                    # TRAINER-A-008 (sibling of prune): a partial rmtree leaves
                    # a half-deleted directory still advertised in the manifest.
                    # Finish the teardown best-effort and DROP the entry so a
                    # later resume never selects the corrupt checkpoint. We
                    # still break (continuing would re-select the same victim
                    # and spin) — but break with the entry REMOVED, not stranded.
                    logger.error(
                        f"Failed to force-prune {victim.path}: {e}. Completing "
                        f"the delete best-effort and dropping the manifest entry "
                        f"so resume never selects a corrupt checkpoint."
                    )
                    try:
                        self._delete_contained_checkpoint_path(victim.path, ignore_errors=True)
                    except Exception as cleanup_err:  # nosec B110 — best-effort
                        logger.warning(
                            f"Best-effort cleanup of partially-force-pruned "
                            f"checkpoint {victim.path} also failed: "
                            f"{cleanup_err}. Dropping the manifest entry "
                            f"regardless."
                        )
                    if victim in self._checkpoints:
                        self._checkpoints.remove(victim)
                    if victim not in pruned:
                        pruned.append(victim)
                    break
            else:
                # Stage C amend BACKEND-B-022: include actionable context so an
                # operator who hits the safety guard has the info they need to
                # decide between "raise the limit" and "file a bug." Pre-fix
                # the log line stopped at "aborting" with no diagnostics.
                current_total_bytes = sum(cp.size_bytes for cp in self._checkpoints)
                current_total_gb = current_total_bytes / (1024**3)
                logger.error(
                    f"force_prune_to_size hit {max_iterations} iteration limit "
                    f"— aborting to prevent infinite loop. State at abort: "
                    f"checkpoints_remaining={len(self._checkpoints)}, "
                    f"total_size_gb={current_total_gb:.2f}, "
                    f"target_size_gb={max_size_gb:.2f}, "
                    f"pruned_this_pass={len(pruned)}. "
                    f"If this is a legitimate large-session, raise "
                    f"force_prune_to_size's max_iterations ceiling (current "
                    f"hard-coded at {max_iterations}); if not, file a bug at "
                    f"https://github.com/mcp-tool-shop-org/backpropagate/issues "
                    f"with the manifest.json + this log line."
                )

            try:
                if not self._save_manifest():
                    logger.warning("Manifest save failed after force prune")
            except Exception as e:
                logger.warning(f"Manifest save error after force prune: {e}")
        return pruned


# =============================================================================
# RUN HISTORY MANAGER
# =============================================================================

class RunHistoryManager:
    """
    Lightweight persistence layer for training run metadata.

    Stores run history as a JSON array in ``run_history.json`` inside the
    output directory.  Each entry captures the key facts about a completed
    training run so they survive process exit and can be queried later.

    Usage:
        from backpropagate.checkpoints import RunHistoryManager

        history = RunHistoryManager("/path/to/output")
        history.record_run({
            "run_id": "abc123",
            "model_name": "llama-7b",
            "final_loss": 0.42,
            ...
        })

        best = history.get_best_run()
        all_runs = history.get_history()
    """

    HISTORY_FILE = "run_history.json"

    # F-003: status taxonomy for lifecycle queries (list-runs --status).
    STATUS_RUNNING = "running"
    STATUS_COMPLETED = "completed"
    STATUS_FAILED = "failed"
    VALID_STATUSES = frozenset({STATUS_RUNNING, STATUS_COMPLETED, STATUS_FAILED})

    # Stage C amend BACKEND-B-003: per-entry schema version. The file
    # itself is a JSON array (changing that shape would break operators
    # mid-flight in v1.3), so we anchor versioning at the entry level.
    # Bump on incompatible per-entry shape changes; leave at "1.0" for
    # additive fields (record_run_* tolerates missing optional fields).
    # v1.4 may introduce a per-file envelope; for now the per-entry tag is
    # enough to flag mismatched-version writers in a mixed-tooling shop.
    CURRENT_ENTRY_SCHEMA_VERSION = "1.0"

    # Fields that a well-formed run entry should contain.
    _EXPECTED_FIELDS = frozenset({
        "run_id",
        "timestamp",
        "model_name",
        "dataset_info",
        "steps",
        "final_loss",
        "loss_history",
        "hyperparameters",
        "duration_seconds",
        "gpu_max_temp",
        "checkpoint_path",
        # F-003 lifecycle fields:
        "status",            # running | completed | failed
        "started_at",        # ISO timestamp at record_run_started
        "completed_at",      # ISO timestamp at record_run_completed / record_run_failed
        "session_kind",      # "single_run" | "multi_run"
        "failure_reason",    # populated only on STATUS_FAILED
        # F-004 model-card / provenance fields:
        "dataset_hash",      # sha256 hex (first 16 chars) of the dataset, when available
        "merge_history",     # list of SLAO merge_result dicts when multi_run mode
        "export_paths",      # list of export directories (populated by export.py)
    })

    # Maximum loss-history samples stored per run to bound file size.
    MAX_LOSS_HISTORY_POINTS = 100

    def __init__(
        self,
        output_dir: str,
        on_record_callback: Callable[[dict[str, Any]], None] | None = None,
        lock_timeout_seconds: float | None = None,
    ) -> None:
        """
        Initialize the run history manager.

        Args:
            output_dir: Directory where ``run_history.json`` will be stored.
            on_record_callback: Stage C amend BACKEND-B-016 — optional
                hook called after every record_run / record_run_started /
                record_run_completed / record_run_failed with the
                normalized entry dict. Use this to ship records to
                external systems (DataDog, ELK, wandb, mlflow, custom
                DB) without wrapping every train() call yourself.
                Callback failures are swallowed (logged at WARN) so a
                broken sink never breaks on-disk persistence. The
                callback is invoked OUTSIDE the on-disk save so it can
                run in parallel with the next write — but it IS
                synchronous; long-running sinks should themselves spawn
                a worker thread / queue.
            lock_timeout_seconds: BACKEND-F-012 (Wave 6a) — maximum wait
                for the cross-platform ``filelock`` advisory lock around
                the load+mutate+save cycle in every public mutator
                (``record_run`` / ``record_run_started`` /
                ``record_run_completed`` / ``record_run_failed`` /
                ``update_run`` / ``delete_run``). When two operators run
                ``backprop train`` against the same output_dir
                simultaneously, the lock serializes their writes so
                neither's entry is silently dropped and ``run_history.json``
                never lands in a truncated mid-write state from two
                interleaved ``json.dump`` calls on the same .tmp file.
                Defaults to :attr:`DEFAULT_LOCK_TIMEOUT_SECONDS` (30s).
                Pass 0 to disable the timeout (block forever) — useful
                for orchestrators that prefer queuing over failing fast.
                On timeout, mutators log a structured error and return
                False rather than raising, so a stuck holder never
                cascades into a hard training failure (history
                persistence is best-effort by Stage C contract).
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self._history_path = self.output_dir / self.HISTORY_FILE
        self._on_record_callback = on_record_callback
        # BACKEND-F-012 (Wave 6a): lock-file path is a sibling of the
        # history file. ``.lock`` suffix is conventional for ``filelock``
        # and lets the file be safely gitignored / cleaned-up by
        # housekeeping tooling without touching the source-of-truth JSON.
        self._lock_path = self.output_dir / f"{self.HISTORY_FILE}.lock"
        self._lock_timeout_seconds = (
            self.DEFAULT_LOCK_TIMEOUT_SECONDS
            if lock_timeout_seconds is None
            else float(lock_timeout_seconds)
        )

    def _fire_callback(self, entry: dict[str, Any]) -> None:
        """Stage C amend BACKEND-B-016: invoke the optional record hook,
        swallowing any exception so a broken sink never breaks on-disk
        persistence. The error is logged at WARN with the callback's
        repr so the operator can correlate failures to a specific sink.
        """
        if self._on_record_callback is None:
            return
        try:
            self._on_record_callback(entry)
        except Exception as cb_err:
            logger.warning(
                f"RunHistoryManager on_record_callback raised "
                f"({type(cb_err).__name__}: {cb_err}); on-disk persistence "
                f"is unaffected but the external sink missed this entry."
            )

    @contextlib.contextmanager
    def _locked_mutate(self, operation: str) -> Iterator[bool]:
        """BACKEND-F-012 (Wave 6a): cross-platform file lock around the
        load+mutate+save cycle in every public mutator.

        Yields True when the lock was acquired (caller proceeds with the
        critical section); yields False when acquisition timed out or
        ``filelock`` is unavailable in a degraded environment (caller
        proceeds WITHOUT serialization — preserves the prior behavior
        rather than failing the training run because of a stuck holder).

        The history-persistence contract is best-effort (see Stage C
        BACKEND-B-006: ``_save`` returns False on failure rather than
        raising, and every caller logs WARN and continues). The lock
        timeout follows the same contract: a stuck holder produces a
        diagnosable log line but never cascades into a hard training
        failure. Two concurrent ``backprop train`` invocations that race
        on this lock will still serialize correctly via the underlying
        OS file-lock; the timeout protects against a *crashed* holder
        whose lock the OS hasn't released (rare on POSIX, possible on
        Windows when a process is force-killed mid-critical-section).

        Args:
            operation: Short tag used in log lines so an operator can
                trace which mutator hit the timeout
                (e.g. "record_run_started", "delete_run"). Not parsed —
                purely cosmetic for triage.
        """
        if not _FILELOCK_AVAILABLE or FileLock is None:
            # Degraded fallback: no lock available. Log at DEBUG (not
            # WARN — a stripped install is a deliberate operator choice
            # and the prior unbounded behavior was the baseline) and
            # proceed without serialization.
            logger.debug(
                f"RunHistoryManager._locked_mutate({operation}): filelock "
                f"unavailable; proceeding without cross-process serialization. "
                f"Concurrent writes from a second process may race."
            )
            yield True
            return

        # ``filelock`` interprets timeout=-1 as block-forever. Our public
        # contract is "0 disables the timeout" so we translate here.
        effective_timeout = self._lock_timeout_seconds
        if effective_timeout <= 0:
            effective_timeout = -1

        lock = FileLock(str(self._lock_path), timeout=effective_timeout)
        try:
            with lock:
                yield True
        except FileLockTimeout:
            # A stuck holder — likely a crashed process whose lock file
            # the OS hasn't released. Log structured + actionable so the
            # operator can decide whether to delete the .lock file (safe
            # ONLY when they know no live process holds it).
            logger.error(
                f"RunHistoryManager._locked_mutate({operation}): lock "
                f"acquisition timed out after {self._lock_timeout_seconds:.1f}s "
                f"on {self._lock_path!s}. A concurrent writer is either still "
                f"holding the lock (legitimate contention) or crashed mid-"
                f"critical-section (stuck lock). If you have verified no live "
                f"process is writing to {self._history_path!s}, manually "
                f"removing {self._lock_path!s} will clear the stuck holder. "
                f"Skipping this mutation to avoid blocking the training run."
            )
            yield False

    # --------------------------------------------------------------------- #
    # Internal helpers
    # --------------------------------------------------------------------- #

    def _load(self) -> list[dict[str, Any]]:
        """Load the history file from disk, returning an empty list on failure.

        Stage C amend BACKEND-B-003: scan loaded entries for unfamiliar
        ``schema_version`` values and WARN once per unique mismatch. The
        scan is non-fatal: forward-compat is best-effort via field
        defaults, backward-compat (entries lacking ``schema_version``) is
        the "0.0" implicit baseline. v1.4 may build a real migrator.
        """
        if not self._history_path.exists():
            return []
        try:
            with open(self._history_path) as f:
                data = json.load(f)
            if isinstance(data, list):
                # Stage C amend BACKEND-B-003: surface schema-version
                # mismatches once per unique value so a mixed-version
                # writer (e.g. v1.2 wrote a row, v1.3 reads it) is
                # diagnosable from a single log line.
                seen_versions: set[str] = set()
                for entry in data:
                    if not isinstance(entry, dict):
                        continue
                    ver = str(entry.get("schema_version") or "0.0")
                    if ver != self.CURRENT_ENTRY_SCHEMA_VERSION and ver not in seen_versions:
                        seen_versions.add(ver)
                        logger.warning(
                            f"run_history.json contains entry with "
                            f"schema_version={ver!r} but this build expects "
                            f"{self.CURRENT_ENTRY_SCHEMA_VERSION!r}. Missing "
                            f"fields will fall back to defaults — re-record "
                            f"the entry under v1.3 to clear this warning."
                        )
                return data
            logger.warning("run_history.json is not a JSON array — resetting")
            return []
        except Exception as e:
            logger.warning(f"Failed to load run history: {e}")
            return []

    def _save(self, history: list[dict[str, Any]]) -> bool:
        """Persist the history list to disk.

        Stage C BACKEND-B-006: atomic write (tmp + fsync + os.replace) so a
        mid-write crash doesn't strand the on-disk ``run_history.json`` in a
        truncated JSON state. ``_load`` falls back to ``[]`` on JSONDecodeError,
        which would silently wipe the operator's session history. The atomic
        contract preserves the last known-good version through SIGKILL / power
        loss / OOM-killer. See companion contract on ``_save_manifest``.

        Returns:
            True on success, False on failure.
        """
        tmp_path = self._history_path.with_suffix(
            self._history_path.suffix + ".tmp"
        )
        try:
            with open(tmp_path, "w") as f:
                json.dump(history, f, indent=2)
                f.flush()
                try:
                    os.fsync(f.fileno())
                except OSError as fsync_err:
                    logger.debug(
                        f"fsync skipped (filesystem unsupported): {fsync_err}"
                    )
            os.replace(tmp_path, self._history_path)
            return True
        except Exception as e:
            logger.error(f"Failed to save run history: {e}")
            try:
                if tmp_path.exists():
                    tmp_path.unlink()
            except OSError:
                pass
            return False

    @staticmethod
    def _downsample_loss_history(
        loss_history: list[float],
        max_points: int,
    ) -> list[float]:
        """Downsample a loss history list to at most *max_points* entries.

        Uses uniform index sampling so the shape of the curve is preserved.
        """
        if len(loss_history) <= max_points:
            return list(loss_history)

        step = len(loss_history) / max_points
        return [
            loss_history[int(i * step)]
            for i in range(max_points)
        ]

    # --------------------------------------------------------------------- #
    # Public API
    # --------------------------------------------------------------------- #

    def record_run(self, run_data: dict[str, Any]) -> dict[str, Any]:
        """
        Append a completed run to the history file.

        The caller provides a dict with run metadata.  Missing fields are
        filled with ``None`` so every entry has a consistent shape.  The
        ``loss_history`` list is downsampled to at most
        :pyattr:`MAX_LOSS_HISTORY_POINTS` entries.

        Args:
            run_data: Dictionary of run metadata.  Expected keys:
                run_id, timestamp, model_name, dataset_info, steps,
                final_loss, loss_history, hyperparameters,
                duration_seconds, gpu_max_temp, checkpoint_path.

        Returns:
            The normalised entry that was persisted.
        """
        # Build a normalised entry with every expected field.
        entry: dict[str, Any] = {}
        for key in self._EXPECTED_FIELDS:
            entry[key] = run_data.get(key)

        # Stage C amend BACKEND-B-003: anchor schema version on every
        # entry we write. Preserve any version the caller passed in
        # explicitly (e.g. test fixtures that simulate older formats).
        if not entry.get("schema_version"):
            entry["schema_version"] = self.CURRENT_ENTRY_SCHEMA_VERSION

        # Ensure a timestamp exists.
        if entry.get("timestamp") is None:
            entry["timestamp"] = datetime.now().isoformat()

        # Downsample loss_history to bound file size.
        if isinstance(entry.get("loss_history"), list):
            entry["loss_history"] = self._downsample_loss_history(
                entry["loss_history"],
                self.MAX_LOSS_HISTORY_POINTS,
            )

        # Persist. BACKEND-F-012 (Wave 6a): the load+mutate+save cycle
        # runs under the cross-platform file lock so a concurrent
        # ``backprop train`` against the same output_dir cannot
        # interleave-and-overwrite this entry. On stuck-lock timeout
        # the helper logs structured + actionable and yields False;
        # we still attempt the write (degraded to prior unlocked
        # behavior) so a crashed sibling never strands fresh entries.
        with self._locked_mutate("record_run"):
            history = self._load()
            history.append(entry)
            if not self._save(history):
                logger.warning(
                    "Run history save failed — entry may be lost on next load"
                )

        logger.info(
            f"Recorded run: id={entry.get('run_id')}, "
            f"final_loss={entry.get('final_loss')}, "
            f"steps={entry.get('steps')}"
        )
        # Stage C amend BACKEND-B-016: fire the external-sink callback
        # after on-disk persistence so a broken sink doesn't strand the
        # in-memory entry.
        self._fire_callback(entry)
        return entry

    def get_history(self) -> list[dict[str, Any]]:
        """
        Load and return the full run history.

        Returns:
            List of run-metadata dicts, oldest first.
        """
        return self._load()

    def get_best_run(self) -> dict[str, Any] | None:
        """
        Return the run with the lowest ``final_loss``.

        Runs where ``final_loss`` is ``None`` are skipped.

        Returns:
            The best run dict, or ``None`` if no runs have a recorded loss.
        """
        history = self._load()
        valid = [r for r in history if r.get("final_loss") is not None]
        if not valid:
            return None
        return min(valid, key=lambda r: r["final_loss"])

    # --------------------------------------------------------------------- #
    # F-003 lifecycle API
    # --------------------------------------------------------------------- #
    # The lifecycle API was added to wire RunHistoryManager into Trainer +
    # MultiRunTrainer so that every training session leaves a queryable record
    # on disk. The flow is:
    #
    #   record_run_started(run_id, ...) -> entry with status="running"
    #   record_run_completed(run_id, ...) -> updates status to "completed"
    #   record_run_failed(run_id, reason) -> updates status to "failed"
    #
    # The lookup helpers (get_run / list_runs / delete_run) back the CLI
    # ``backprop list-runs`` and ``backprop show-run`` subcommands.

    def record_run_started(
        self,
        run_id: str,
        model_name: str | None = None,
        dataset_info: Any = None,
        hyperparameters: dict[str, Any] | None = None,
        session_kind: str = "single_run",
        checkpoint_path: str | None = None,
        dataset_hash: str | None = None,
    ) -> dict[str, Any]:
        """Record the start of a training run (status="running").

        Each entry is keyed by ``run_id``; calling ``record_run_started``
        twice with the same run_id updates the existing entry in place
        rather than creating a duplicate. This is the foundation for the
        F-002 resume flow (an in-progress entry signals "this run can be
        resumed from its checkpoint").
        """
        now = datetime.now().isoformat()
        entry: dict[str, Any] = dict.fromkeys(self._EXPECTED_FIELDS)
        entry.update({
            "run_id": run_id,
            "timestamp": now,
            "started_at": now,
            "status": self.STATUS_RUNNING,
            "session_kind": session_kind,
            "model_name": model_name,
            "dataset_info": dataset_info,
            "dataset_hash": dataset_hash,
            "hyperparameters": hyperparameters or {},
            "checkpoint_path": checkpoint_path,
            "loss_history": [],
            "merge_history": [],
            "export_paths": [],
            # Stage C amend BACKEND-B-003: anchor schema version on every
            # entry we write so a future reader can detect mismatch.
            "schema_version": self.CURRENT_ENTRY_SCHEMA_VERSION,
        })

        # BACKEND-F-012 (Wave 6a): load+mutate+save under file lock so a
        # concurrent ``backprop train`` start against the same output_dir
        # cannot interleave with the idempotent replace below.
        with self._locked_mutate("record_run_started"):
            history = self._load()
            # Replace any existing entry with the same run_id (idempotent start).
            history = [r for r in history if r.get("run_id") != run_id]
            history.append(entry)
            if not self._save(history):
                logger.warning("record_run_started: save failed")

        logger.info(
            f"Recorded run start: run_id={run_id} model={model_name} "
            f"session_kind={session_kind}"
        )
        # Stage C amend BACKEND-B-016: fire the external-sink callback.
        self._fire_callback(entry)
        return entry

    def record_run_completed(
        self,
        run_id: str,
        final_loss: float | None = None,
        loss_history: list[float] | None = None,
        steps: int | None = None,
        duration_seconds: float | None = None,
        gpu_max_temp: float | None = None,
        checkpoint_path: str | None = None,
        merge_history: list[dict[str, Any]] | None = None,
        extra: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Mark a previously-started run as completed and persist final metrics.

        BACKEND-F-012 (Wave 6a): the load+mutate+save cycle runs under
        the cross-platform file lock so a concurrent writer (another
        ``backprop train`` against the same output_dir, or a multi-run
        session firing record_run_completed simultaneously) cannot
        clobber this update.
        """
        with self._locked_mutate("record_run_completed"):
            entry = self._mutate_completed(
                run_id=run_id,
                final_loss=final_loss,
                loss_history=loss_history,
                steps=steps,
                duration_seconds=duration_seconds,
                gpu_max_temp=gpu_max_temp,
                checkpoint_path=checkpoint_path,
                merge_history=merge_history,
                extra=extra,
            )
        logger.info(
            f"Recorded run completed: run_id={run_id} final_loss={final_loss}"
        )
        # Stage C amend BACKEND-B-016: fire the external-sink callback.
        self._fire_callback(entry)
        return entry

    def _mutate_completed(
        self,
        run_id: str,
        final_loss: float | None,
        loss_history: list[float] | None,
        steps: int | None,
        duration_seconds: float | None,
        gpu_max_temp: float | None,
        checkpoint_path: str | None,
        merge_history: list[dict[str, Any]] | None,
        extra: dict[str, Any] | None,
    ) -> dict[str, Any]:
        """BACKEND-F-012 (Wave 6a): inner critical section for
        record_run_completed. Extracted so the lock context wraps the
        load+mutate+save cycle in one place without the public
        signature having to change.
        """
        history = self._load()
        matched = False
        now = datetime.now().isoformat()
        for entry in history:
            if entry.get("run_id") != run_id:
                continue
            matched = True
            entry["status"] = self.STATUS_COMPLETED
            entry["completed_at"] = now
            if final_loss is not None:
                entry["final_loss"] = final_loss
            if loss_history is not None:
                entry["loss_history"] = self._downsample_loss_history(
                    loss_history,
                    self.MAX_LOSS_HISTORY_POINTS,
                )
            if steps is not None:
                entry["steps"] = steps
            if duration_seconds is not None:
                entry["duration_seconds"] = duration_seconds
            if gpu_max_temp is not None:
                entry["gpu_max_temp"] = gpu_max_temp
            if checkpoint_path is not None:
                entry["checkpoint_path"] = checkpoint_path
            if merge_history is not None:
                entry["merge_history"] = merge_history
            if extra:
                for key, value in extra.items():
                    entry[key] = value
            break

        if not matched:
            # No started-record found — synthesize one so we don't silently
            # drop the completion signal. This can happen if the caller
            # forgot record_run_started, or if record_run_started's save
            # failed.
            logger.warning(
                f"record_run_completed: no started record for run_id={run_id}; "
                "synthesizing entry"
            )
            entry = dict.fromkeys(self._EXPECTED_FIELDS)
            entry.update({
                "run_id": run_id,
                "timestamp": now,
                "completed_at": now,
                "status": self.STATUS_COMPLETED,
                "final_loss": final_loss,
                "loss_history": self._downsample_loss_history(
                    loss_history or [],
                    self.MAX_LOSS_HISTORY_POINTS,
                ),
                "steps": steps,
                "duration_seconds": duration_seconds,
                "gpu_max_temp": gpu_max_temp,
                "checkpoint_path": checkpoint_path,
                "merge_history": merge_history or [],
                "export_paths": [],
                # Stage C amend BACKEND-B-003: anchor schema version on
                # synthesized entries too.
                "schema_version": self.CURRENT_ENTRY_SCHEMA_VERSION,
            })
            if extra:
                entry.update(extra)
            history.append(entry)

        if not self._save(history):
            logger.warning("record_run_completed: save failed")
        return entry

    def record_run_failed(
        self,
        run_id: str,
        failure_reason: str,
        loss_history: list[float] | None = None,
        duration_seconds: float | None = None,
        checkpoint_path: str | None = None,
        extra: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Mark a previously-started run as failed and persist the failure reason.

        BACKEND-F-012 (Wave 6a): the load+mutate+save cycle runs under
        the cross-platform file lock so a concurrent writer cannot
        clobber this update.
        """
        with self._locked_mutate("record_run_failed"):
            entry = self._mutate_failed(
                run_id=run_id,
                failure_reason=failure_reason,
                loss_history=loss_history,
                duration_seconds=duration_seconds,
                checkpoint_path=checkpoint_path,
                extra=extra,
            )
        logger.info(
            f"Recorded run failed: run_id={run_id} reason={failure_reason}"
        )
        # Stage C amend BACKEND-B-016: fire the external-sink callback.
        self._fire_callback(entry)
        return entry

    def _mutate_failed(
        self,
        run_id: str,
        failure_reason: str,
        loss_history: list[float] | None,
        duration_seconds: float | None,
        checkpoint_path: str | None,
        extra: dict[str, Any] | None,
    ) -> dict[str, Any]:
        """BACKEND-F-012 (Wave 6a): inner critical section for
        record_run_failed. Extracted so the lock context wraps the
        load+mutate+save cycle in one place without the public
        signature having to change.
        """
        history = self._load()
        matched = False
        now = datetime.now().isoformat()
        for entry in history:
            if entry.get("run_id") != run_id:
                continue
            matched = True
            entry["status"] = self.STATUS_FAILED
            entry["completed_at"] = now
            entry["failure_reason"] = failure_reason
            if loss_history is not None:
                entry["loss_history"] = self._downsample_loss_history(
                    loss_history,
                    self.MAX_LOSS_HISTORY_POINTS,
                )
            if duration_seconds is not None:
                entry["duration_seconds"] = duration_seconds
            if checkpoint_path is not None:
                entry["checkpoint_path"] = checkpoint_path
            if extra:
                for key, value in extra.items():
                    entry[key] = value
            break

        if not matched:
            logger.warning(
                f"record_run_failed: no started record for run_id={run_id}; "
                "synthesizing entry"
            )
            entry = dict.fromkeys(self._EXPECTED_FIELDS)
            entry.update({
                "run_id": run_id,
                "timestamp": now,
                "completed_at": now,
                "status": self.STATUS_FAILED,
                "failure_reason": failure_reason,
                "loss_history": self._downsample_loss_history(
                    loss_history or [],
                    self.MAX_LOSS_HISTORY_POINTS,
                ),
                "duration_seconds": duration_seconds,
                "checkpoint_path": checkpoint_path,
                "merge_history": [],
                "export_paths": [],
                # Stage C amend BACKEND-B-003: anchor schema version on
                # synthesized entries too.
                "schema_version": self.CURRENT_ENTRY_SCHEMA_VERSION,
            })
            if extra:
                entry.update(extra)
            history.append(entry)

        if not self._save(history):
            logger.warning("record_run_failed: save failed")
        return entry

    def update_run(
        self,
        run_id: str,
        **fields: Any,
    ) -> dict[str, Any] | None:
        """Patch fields on an existing run entry.

        Returns the updated entry, or ``None`` if the run_id was not found.
        Used by export.py to append to ``export_paths`` and by the resume
        path to roll ``status`` from "failed" back to "running".

        BACKEND-F-012 (Wave 6a): the load+mutate+save cycle runs under
        the cross-platform file lock so a concurrent writer cannot
        interleave with this patch.
        """
        if not fields:
            return self.get_run(run_id)

        with self._locked_mutate("update_run"):
            history = self._load()
            updated: dict[str, Any] | None = None
            for entry in history:
                if entry.get("run_id") != run_id:
                    continue
                for key, value in fields.items():
                    entry[key] = value
                updated = entry
                break

            if updated is None:
                logger.warning(f"update_run: run_id={run_id} not found")
                return None

            if not self._save(history):
                logger.warning("update_run: save failed")
        return updated

    def get_run(self, run_id: str) -> dict[str, Any] | None:
        """Return the run entry for ``run_id`` or ``None`` if not present.

        Supports partial-prefix matching for operator convenience: if no
        exact match is found and ``run_id`` is a strict prefix of exactly
        one entry's run_id, return that entry. (CLI users typically only
        type the first 8-12 hex chars.)
        """
        history = self._load()
        for entry in history:
            if entry.get("run_id") == run_id:
                return entry
        # Partial-prefix fallback.
        prefix_matches = [
            entry for entry in history
            if isinstance(entry.get("run_id"), str)
            and entry["run_id"].startswith(run_id)
        ]
        if len(prefix_matches) == 1:
            return prefix_matches[0]
        return None

    def list_runs(
        self,
        status: str | None = None,
        limit: int | None = None,
    ) -> list[dict[str, Any]]:
        """Return all run entries, most recent first.

        Args:
            status: Optional filter — one of ``running`` / ``completed`` /
                ``failed``. Invalid values raise ``ValueError``.
            limit: Optional cap on the number of entries returned.

        Returns:
            List of run dicts, newest-first (by ``started_at`` / ``timestamp``).
        """
        if status is not None and status not in self.VALID_STATUSES:
            raise ValueError(
                f"Invalid status '{status}'. Expected one of: "
                f"{sorted(self.VALID_STATUSES)}"
            )

        history = self._load()
        if status is not None:
            history = [r for r in history if r.get("status") == status]

        # Sort newest-first using the best timestamp we have. ``started_at``
        # is the lifecycle-API field; pre-lifecycle entries only carry
        # ``timestamp``. Use whichever is present.
        def _sort_key(entry: dict[str, Any]) -> str:
            return str(
                entry.get("started_at")
                or entry.get("timestamp")
                or ""
            )

        history.sort(key=_sort_key, reverse=True)

        if limit is not None and limit > 0:
            history = history[:limit]
        return history

    def delete_run(self, run_id: str) -> bool:
        """Remove a run entry by ``run_id``. Returns True on success.

        BACKEND-F-012 (Wave 6a): the load+mutate+save cycle runs under
        the cross-platform file lock so a concurrent writer cannot
        clobber this delete.
        """
        with self._locked_mutate("delete_run"):
            history = self._load()
            before = len(history)
            history = [r for r in history if r.get("run_id") != run_id]
            if len(history) == before:
                logger.warning(f"delete_run: run_id={run_id} not found")
                return False
            if not self._save(history):
                logger.warning("delete_run: save failed")
                return False
        logger.info(f"Deleted run history entry: run_id={run_id}")
        return True

    # Stage C amend BACKEND-B-006: default stale-threshold for in-progress
    # entries. Sessions SIGKILLed before ``record_run_failed`` could fire
    # leave ``status='running'`` on disk forever; the F-002 auto-resume
    # path would otherwise pick up months-old orphans every time the
    # operator started a fresh session in the same output dir. 24h is a
    # generous floor — operators with genuinely long-running sessions can
    # raise it via the ``stale_threshold_seconds`` kwarg.
    DEFAULT_IN_PROGRESS_TTL_SECONDS: float = 24 * 60 * 60  # 24 hours

    # BACKEND-F-012 (Wave 6a): default lock acquisition timeout for the
    # ``_locked_mutate`` cross-platform file lock around mutators. Two
    # concurrent ``backprop train`` invocations against the same output_dir
    # race on ``run_history.json``: both load → both mutate → both save,
    # last writer wins, the earlier writer's entry is silently discarded
    # AND under unlucky timing the on-disk JSON ends up truncated mid-write
    # because two ``json.dump`` calls interleave on the same .tmp file.
    # The lock serializes the whole load+mutate+save cycle. 30s is a
    # generous floor — the per-mutation critical section is sub-millisecond
    # in practice (single JSON read + list append + JSON write of ≤MAX_LOSS
    # entries); anything approaching the floor signals a stuck holder
    # (crashed process whose lock file the OS hasn't released) and the
    # operator should triage rather than wait quietly. Override via
    # ``lock_timeout_seconds`` constructor kwarg.
    DEFAULT_LOCK_TIMEOUT_SECONDS: float = 30.0

    def in_progress_runs(
        self,
        stale_threshold_seconds: float | None = None,
    ) -> list[dict[str, Any]]:
        """Return runs that are currently in the ``running`` state.

        Used by the F-002 resume auto-detect path so a crashed multi-run
        can be picked up without an explicit ``--resume <run-id>``.

        Stage C amend BACKEND-B-006: filter out stale entries whose
        ``started_at`` is older than ``stale_threshold_seconds`` (default
        24h). The pre-fix behavior auto-resumed any ``status='running'``
        entry regardless of age, which produced confusing "No checkpoint
        found for run_id=X" warnings when an operator's NEXT fresh session
        unexpectedly latched onto a months-old orphan from a crashed
        session whose checkpoints had since been cleaned up.

        Args:
            stale_threshold_seconds: Maximum age (in seconds) for an entry
                to be considered live. Entries older than this are SKIPPED
                from the returned list AND logged so the operator sees what
                was filtered. Pass 0.0 to disable the filter entirely
                (prior unbounded behavior). ``None`` uses
                :attr:`DEFAULT_IN_PROGRESS_TTL_SECONDS`.

        Returns:
            List of run dicts in ``status='running'`` whose ``started_at``
            is within the TTL.
        """
        from datetime import datetime as _dt

        if stale_threshold_seconds is None:
            stale_threshold_seconds = self.DEFAULT_IN_PROGRESS_TTL_SECONDS

        running = [
            r for r in self._load()
            if r.get("status") == self.STATUS_RUNNING
        ]

        if stale_threshold_seconds <= 0.0 or not running:
            return running

        now = _dt.now()
        live: list[dict[str, Any]] = []
        skipped = 0
        for entry in running:
            ts = entry.get("started_at") or entry.get("timestamp")
            if not ts:
                # No timestamp anchor — keep it (pre-lifecycle entries
                # predate ``started_at``; better to surface than to drop).
                live.append(entry)
                continue
            try:
                parsed = _dt.fromisoformat(str(ts))
                # TRAINER-A-101: the subtraction must live INSIDE the guard.
                # ``now`` is tz-naive; a tz-AWARE ``parsed`` makes
                # ``now - parsed`` raise ``TypeError`` (can't subtract offset-
                # aware from offset-naive). Pre-fix this TypeError escaped the
                # guard and crashed in_progress_runs() (the F-002 auto-resume
                # path). Treat the mixed-tz case like a parse failure: keep the
                # entry so the operator can triage rather than crashing.
                age_seconds = (now - parsed).total_seconds()
            except (ValueError, TypeError):
                # Unparseable OR mixed-tz timestamp — keep so the operator can
                # triage rather than silently dropping a real session.
                live.append(entry)
                continue
            if age_seconds <= stale_threshold_seconds:
                live.append(entry)
            else:
                skipped += 1
                logger.warning(
                    f"in_progress_runs: skipping stale entry "
                    f"run_id={entry.get('run_id')!r} age={age_seconds:.0f}s "
                    f"(threshold={stale_threshold_seconds:.0f}s); the "
                    f"process_id is unknown to this OS and the checkpoint "
                    f"on disk may have been cleaned up. Re-run with "
                    f"resume_from=<run-id> to force-pick this entry, OR "
                    f"call ``delete_run({entry.get('run_id')!r})`` to clear it."
                )
        if skipped:
            logger.info(
                f"in_progress_runs: filtered {skipped} stale entries "
                f"(threshold={stale_threshold_seconds:.0f}s); "
                f"{len(live)} live."
            )
        return live


# =============================================================================
# CRASH-SAFE PROMOTE OF A STAGED SAVE DIRECTORY
# =============================================================================
#
# Trainer.save / export_lora / SLAOMerger.save stage their output in a sibling
# ``<target>.partial`` directory and promote it here. Pre-fix each of them
# replaced the WHOLE target directory (rename-aside or rmtree, then move). The
# CLI saves into the same directory the Trainer uses as ``output_dir``, so
# every ``backprop train --output X`` deleted X's run_history.json, its
# checkpoint-N/ dirs and any unrelated files the operator kept there.
#
# The promote now replaces only the top-level entries the save produced.
# Crash safety is kept with a journal: before anything moves, the list of
# entries is written to ``<target>.backup.json``; each prior entry is renamed
# into ``<target>.backup/`` before the new one moves in. Deleting the journal
# is the commit point. If the process dies before that,
# recover_interrupted_promote() (called at the start of the next save) rolls
# every journaled entry back, so the target holds the complete prior save,
# never a mix of old and new files.

# Top-level model / tokenizer artefacts a Hugging Face save may write. A save
# owns all of them, so the ones it did not write this time are retired with
# the promote: otherwise a merged or full save into a folder that held an
# earlier LoRA keeps adapter_config.json (transformers then loads the OLD
# adapter on top of the base model), and a sharded save keeps an earlier
# single-file model.safetensors (which transformers loads before the index).
# Both load without an error, which is why they cannot be left to the user.
HF_SAVE_ARTIFACT_PATTERNS: tuple[str, ...] = (
    "adapter_config.json",
    "adapter_model.safetensors",
    "adapter_model.bin",
    "config.json",
    "generation_config.json",
    "model.safetensors",
    "model-*-of-*.safetensors",
    "model.safetensors.index.json",
    "pytorch_model.bin",
    "pytorch_model-*-of-*.bin",
    "pytorch_model.bin.index.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "tokenizer.model",
    "special_tokens_map.json",
    "added_tokens.json",
    "vocab.json",
    "merges.txt",
    "chat_template.jinja",
    "chat_template.json",
)


def _promote_backup_path(target: Path) -> Path:
    return target.with_name(target.name + ".backup")


def _promote_journal_path(target: Path) -> Path:
    return target.with_name(target.name + ".backup.json")


def _remove_entry(path: Path) -> None:
    if path.is_dir() and not path.is_symlink():
        shutil.rmtree(path)
    else:
        path.unlink()


def _is_safe_promote_entry_name(name: Any) -> bool:
    """True only for a plain, single-segment entry name inside target/backup."""
    if not isinstance(name, str) or not name or name in (".", ".."):
        return False
    if "/" in name or "\\" in name or "\x00" in name:
        return False
    p = Path(name)
    return not p.is_absolute() and len(p.parts) == 1 and p.name == name


def _resolve_promote_child(root: Path, name: Any) -> Path:
    """Resolve a journal entry name strictly as a non-symlink direct child of ``root``."""
    if not isinstance(name, str) or not _is_safe_promote_entry_name(name):
        raise ValueError(f"Unsafe promote journal entry name: {name!r}")
    root_resolved = root.resolve(strict=False)
    child = root / name
    if child.is_symlink():
        raise ValueError(f"Refusing symlink promote entry: {child}")
    child_resolved = child.resolve(strict=False)
    if child_resolved.parent != root_resolved or not child_resolved.is_relative_to(root_resolved):
        raise ValueError(f"Promote journal entry escapes {root}: {name!r}")
    return child


def _rollback_promote(target: Path, backup: Path, entries: list[dict[str, Any]]) -> None:
    """Undo a promote: restore each backed-up prior entry, drop new ones."""
    if not isinstance(entries, list):
        raise ValueError("Promote journal 'entries' must be a list")
    validated: list[tuple[Path, Path, bool]] = []
    for entry in entries:
        if not isinstance(entry, dict) or "name" not in entry or "had_prior" not in entry:
            raise ValueError(f"Malformed promote journal entry: {entry!r}")
        if not isinstance(entry["had_prior"], bool):
            raise ValueError(f"Promote journal entry 'had_prior' must be a bool: {entry!r}")
        name = entry["name"]
        dst = _resolve_promote_child(target, name)
        bak = _resolve_promote_child(backup, name)
        validated.append((dst, bak, entry["had_prior"]))
    for dst, bak, had_prior in validated:
        if os.path.lexists(bak):
            if os.path.lexists(dst):
                _remove_entry(dst)
            os.rename(bak, dst)
        elif not had_prior and os.path.lexists(dst):
            _remove_entry(dst)


def recover_interrupted_promote(target: str | Path) -> None:
    """Resolve what an interrupted :func:`promote_partial_dir` left behind.

    * A journal means the promote never committed: roll it back so ``target``
      holds the complete prior save again.
    * A ``.backup`` without a journal and with no ``target`` is a whole-dir
      backup left by a pre-1.8.2 save that crashed mid-promote: move it back.
    * A ``.backup`` without a journal next to a live ``target`` is a committed
      promote whose cleanup did not finish: delete it.

    Never raises; a failure is logged and the leftovers stay on disk, where
    the next :func:`promote_partial_dir` refuses to run until they are dealt
    with.
    """
    target = Path(target)
    backup = _promote_backup_path(target)
    journal = _promote_journal_path(target)
    try:
        if target.is_symlink() or backup.is_symlink() or journal.is_symlink():
            raise ValueError(
                f"Refusing promote recovery involving symlink path(s): "
                f"target={target}, backup={backup}, journal={journal}"
            )
        if journal.exists():
            data = json.loads(journal.read_text(encoding="utf-8"))
            if not isinstance(data, dict) or "entries" not in data:
                raise ValueError("Promote journal must be a JSON object with an 'entries' list")
            entries = data["entries"]
            logger.warning(
                "Rolling back an interrupted save into %s: restoring the prior "
                "files from %s.", target, backup,
            )
            _rollback_promote(target, backup, entries)
            journal.unlink()
            if backup.exists() and not backup.is_symlink():
                shutil.rmtree(backup, ignore_errors=True)
        elif backup.exists():
            if not target.exists():
                logger.warning(
                    "Recovering checkpoint from a previous crashed save: "
                    "promoting %s back to %s (the active checkpoint was missing).",
                    backup, target,
                )
                shutil.move(str(backup), str(target))
            else:
                shutil.rmtree(backup, ignore_errors=True)
    except (OSError, ValueError, KeyError, TypeError) as e:
        logger.warning(
            "Could not resolve the leftovers of an interrupted save into %s "
            "(%s). The prior files are in %s; journal: %s.",
            target, e, backup, journal,
        )


def promote_partial_dir(
    partial: str | Path,
    target: str | Path,
    owned_names: tuple[str, ...] = (),
) -> None:
    """Move every top-level entry of ``partial`` into ``target``, crash-safely.

    Entries already in ``target`` that ``partial`` does not contain (run
    history, ``checkpoint-N/`` dirs, the operator's own files) are left
    untouched, except those matching ``owned_names`` (``fnmatch`` patterns,
    case-sensitive): files the save owns but did not write this time (e.g.
    Trainer.save's ``run_id``, or an earlier save's model files — see
    :data:`HF_SAVE_ARTIFACT_PATTERNS`), which are removed so a stale one
    cannot describe or shadow the new files. A same-named entry
    is replaced as a whole. On an exception
    the prior entries are restored before it propagates; on a crash the
    journal lets :func:`recover_interrupted_promote` restore them.

    ``partial`` is consumed (moved or emptied) on success.

    Raises:
        NotADirectoryError: ``target`` exists and is not a directory.
        FileExistsError: an unresolved earlier promote is still on disk.
        OSError: a move failed (the prior entries have been restored).
    """
    partial = Path(partial)
    target = Path(target)
    if not os.path.lexists(target):
        shutil.move(str(partial), str(target))
        return
    if not target.is_dir():
        raise NotADirectoryError(f"Save target exists and is not a directory: {target}")

    backup = _promote_backup_path(target)
    journal = _promote_journal_path(target)
    if os.path.lexists(backup) or os.path.lexists(journal):
        raise FileExistsError(
            f"An earlier interrupted save left {backup} / {journal} behind and "
            f"it could not be resolved automatically. Check whether {target} "
            f"holds the files you expect, then remove the leftovers."
        )

    entries: list[dict[str, Any]] = [
        {"name": p.name, "had_prior": os.path.lexists(target / p.name)}
        for p in sorted(partial.iterdir())
    ]
    staged = {entry["name"] for entry in entries}
    entries += [
        {"name": p.name, "had_prior": True, "remove": True}
        for p in sorted(target.iterdir())
        if p.name not in staged
        and any(fnmatch.fnmatchcase(p.name, pattern) for pattern in owned_names)
    ]
    backup.mkdir()
    tmp_journal = journal.with_name(journal.name + ".tmp")
    tmp_journal.write_text(json.dumps({"entries": entries}), encoding="utf-8")
    os.replace(tmp_journal, journal)

    try:
        for entry in entries:
            name = entry["name"]
            if entry["had_prior"]:
                os.rename(target / name, backup / name)
            if not entry.get("remove"):
                shutil.move(str(partial / name), str(target / name))
    except BaseException:
        try:
            _rollback_promote(target, backup, entries)
            journal.unlink()
            shutil.rmtree(backup, ignore_errors=True)
            logger.warning("Save into %s failed; restored the prior files.", target)
        except OSError as restore_err:
            logger.error(
                "Save into %s failed AND restoring the prior files failed: %s. "
                "They are in %s; the next save retries the restore.",
                target, restore_err, backup,
            )
        raise

    # Commit point: from here on the new files are the save.
    journal.unlink()
    shutil.rmtree(backup, ignore_errors=True)
