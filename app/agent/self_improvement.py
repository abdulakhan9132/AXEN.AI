"""AEXN AI — Secure Autonomous Self-Improvement Controller.

Implements the controlled lifecycle:
PLAN → INSPECT → EXPERIMENT → TEST → EVALUATE → REPORT → APPROVAL → APPLY → ROLLBACK

Protects production source files, historical model checkpoints, tokenizers,
datasets, and system security controls with non-bypassable boundaries.
"""
from __future__ import annotations

import difflib
import gc
import hashlib
import json
import logging
import os
from pathlib import Path
import shutil
import sqlite3
import stat
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional, Tuple, Union
import uuid

import psutil

from app.security.human_authority import HumanApprovalAuthority, HumanApprovalTicket
from app.security.self_improvement_policy import (
    AutonomyLevel,
    PROTECTED_EXACT_FILES,
    PROTECTED_PREFIXES,
    ResourceLimitError,
    SecurityViolation,
    SelfImprovementSecurityPolicy,
    STEP_3671_CHECKPOINT,
    TOKENIZER_JSON,
)

logger = logging.getLogger("aexn.self_improvement")


class SelfImprovementController:
    """Coordinates autonomous self-improvement with strict safety invariants."""

    def __init__(
        self,
        workspace_root: Optional[Path | str] = None,
        db_path: Optional[Path | str] = None,
        autonomy_level: AutonomyLevel = AutonomyLevel.LEVEL_2,
        human_authority: Optional[HumanApprovalAuthority] = None,
    ) -> None:
        self.workspace_root = Path(workspace_root or Path(__file__).resolve().parents[2]).resolve()
        self.policy = SelfImprovementSecurityPolicy(self.workspace_root, default_level=autonomy_level)
        self.db_path = Path(db_path or (self.workspace_root / "data" / "agent_memory.db")).resolve()
        self.experiments_root = self.workspace_root / ".axen_experiments"
        self.backups_root = self.workspace_root / ".backups" / "self_improvement"
        self.human_authority = human_authority or HumanApprovalAuthority()
        self._init_db()

    @staticmethod
    def compute_change_hash(patches: Dict[str, str]) -> str:
        """Compute deterministic SHA-256 hash of all candidate patches."""
        h = hashlib.sha256()
        for rel in sorted(patches.keys()):
            h.update(rel.encode("utf-8"))
            h.update(b"\x00")
            h.update(patches[rel].encode("utf-8"))
            h.update(b"\x00")
        return h.hexdigest()

    def _init_db(self) -> None:
        """Initialize persistent SQLite experiment history using existing memory storage."""
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(str(self.db_path)) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS experiment_history (
                    experiment_id TEXT PRIMARY KEY,
                    objective TEXT NOT NULL,
                    autonomy_level INTEGER NOT NULL,
                    files_changed TEXT NOT NULL,
                    commands_executed TEXT NOT NULL,
                    test_results TEXT NOT NULL,
                    resource_usage TEXT NOT NULL,
                    approval_status TEXT NOT NULL,
                    rollback_status TEXT NOT NULL,
                    final_outcome TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    metadata TEXT DEFAULT '{}'
                )
                """
            )
            conn.commit()

    def save_experiment_record(self, record: Dict[str, Any]) -> None:
        """Persist or update experiment status in SQLite."""
        now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        created_at = record.get("created_at", now)
        with sqlite3.connect(str(self.db_path)) as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO experiment_history
                (experiment_id, objective, autonomy_level, files_changed, commands_executed,
                 test_results, resource_usage, approval_status, rollback_status, final_outcome,
                 created_at, updated_at, metadata)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record["experiment_id"],
                    record.get("objective", "unspecified"),
                    int(record.get("autonomy_level", self.policy.autonomy_level)),
                    json.dumps(record.get("files_changed", []), ensure_ascii=False),
                    json.dumps(record.get("commands_executed", []), ensure_ascii=False),
                    json.dumps(record.get("test_results", {}), ensure_ascii=False),
                    json.dumps(record.get("resource_usage", {}), ensure_ascii=False),
                    record.get("approval_status", "none"),
                    record.get("rollback_status", "none"),
                    record.get("final_outcome", "pending"),
                    created_at,
                    now,
                    json.dumps(record.get("metadata", {}), ensure_ascii=False),
                ),
            )
            conn.commit()

    def get_experiment_record(self, experiment_id: str) -> Optional[Dict[str, Any]]:
        with sqlite3.connect(str(self.db_path)) as conn:
            conn.row_factory = sqlite3.Row
            cursor = conn.execute("SELECT * FROM experiment_history WHERE experiment_id = ?", (experiment_id,))
            row = cursor.fetchone()
            if not row:
                return None
            return {
                "experiment_id": row["experiment_id"],
                "objective": row["objective"],
                "autonomy_level": row["autonomy_level"],
                "files_changed": json.loads(row["files_changed"] or "[]"),
                "commands_executed": json.loads(row["commands_executed"] or "[]"),
                "test_results": json.loads(row["test_results"] or "{}"),
                "resource_usage": json.loads(row["resource_usage"] or "{}"),
                "approval_status": row["approval_status"],
                "rollback_status": row["rollback_status"],
                "final_outcome": row["final_outcome"],
                "created_at": row["created_at"],
                "updated_at": row["updated_at"],
                "metadata": json.loads(row["metadata"] or "{}"),
            }

    # -----------------------------------------------------------------------
    # Step 1: PLAN
    # -----------------------------------------------------------------------
    def plan(self, objective: str, target_files: List[str]) -> Dict[str, Any]:
        """PLAN — Identify a specific problem and target files for investigation."""
        self.policy.check_can_experiment()
        self.policy.check_resources_before_task(is_training=False)

        # Validate that targets do not target protected files
        for f in target_files:
            rel = self.policy.relative_posix(f)
            if self.policy.is_protected(rel):
                raise SecurityViolation(f"Target file is protected and cannot be modified: {rel}")

        experiment_id = f"exp-{time.strftime('%Y%m%d')}-{uuid.uuid4().hex[:8]}"
        self.policy.register_active_experiment(experiment_id)

        exp_dir = self.experiments_root / experiment_id
        exp_dir.mkdir(parents=True, exist_ok=True)

        record = {
            "experiment_id": experiment_id,
            "objective": objective,
            "autonomy_level": int(self.policy.autonomy_level),
            "files_changed": [self.policy.relative_posix(f) for f in target_files],
            "commands_executed": [],
            "test_results": {},
            "resource_usage": {
                "start_ram_available_mb": psutil.virtual_memory().available / (1024 * 1024),
            },
            "approval_status": "none",
            "rollback_status": "none",
            "final_outcome": "planned",
            "metadata": {
                "stage_dir": str(exp_dir),
                "target_files": [self.policy.relative_posix(f) for f in target_files],
            },
        }
        self.save_experiment_record(record)
        logger.info("Planned experiment %s: %s", experiment_id, objective)
        return record

    # -----------------------------------------------------------------------
    # Step 2: INSPECT
    # -----------------------------------------------------------------------
    def inspect(self, experiment_id: str) -> Dict[str, Any]:
        """INSPECT — Examine relevant code, verify hashes, and record baseline state."""
        record = self.get_experiment_record(experiment_id)
        if not record:
            raise ValueError(f"Unknown experiment: {experiment_id}")
        if self.policy.is_stopped:
            raise SecurityViolation("System is stopped")

        baseline_manifest = {}
        for rel in record["files_changed"]:
            src = self.workspace_root / rel
            if src.is_file():
                baseline_manifest[rel] = {
                    "exists": True,
                    "sha256": self.policy.compute_sha256(src),
                    "size_bytes": src.stat().st_size,
                }
            else:
                baseline_manifest[rel] = {
                    "exists": False,
                    "sha256": None,
                    "size_bytes": 0,
                }

        record["metadata"]["baseline_manifest"] = baseline_manifest
        record["final_outcome"] = "inspected"
        self.save_experiment_record(record)
        return record

    # -----------------------------------------------------------------------
    # Step 3: EXPERIMENT
    # -----------------------------------------------------------------------
    def experiment(
        self,
        experiment_id: str,
        proposed_patches: Dict[str, str],
    ) -> Dict[str, Any]:
        """EXPERIMENT — Prepare a candidate improvement in an isolated workspace.

        Production source files remain 100% untouched.
        """
        record = self.get_experiment_record(experiment_id)
        if not record:
            raise ValueError(f"Unknown experiment: {experiment_id}")
        self.policy.check_can_experiment()

        stage_dir = Path(record["metadata"]["stage_dir"])
        stage_dir.mkdir(parents=True, exist_ok=True)

        diffs = {}
        # Apply proposed changes ONLY in stage_dir
        for rel_path, new_content in proposed_patches.items():
            rel = self.policy.relative_posix(rel_path)
            self.policy.validate_write_permission(rel, is_experimental_workspace=True)

            target = stage_dir / rel
            target.parent.mkdir(parents=True, exist_ok=True)

            # Original text for diff
            orig_src = self.workspace_root / rel
            orig_text = orig_src.read_text(encoding="utf-8") if orig_src.is_file() else ""

            target.write_text(new_content, encoding="utf-8")

            diff = "".join(
                difflib.unified_diff(
                    orig_text.splitlines(keepends=True),
                    new_content.splitlines(keepends=True),
                    fromfile=f"a/{rel}",
                    tofile=f"b/{rel}",
                )
            )
            diffs[rel] = diff

        change_hash = self.compute_change_hash(proposed_patches)
        record["metadata"]["candidate_diffs"] = diffs
        record["metadata"]["change_hash"] = change_hash
        record["final_outcome"] = "experimenting"
        self.save_experiment_record(record)
        logger.info("Experiment %s: staged %d candidate files in isolation (hash=%s)", experiment_id, len(proposed_patches), change_hash[:8])
        return record

    # -----------------------------------------------------------------------
    # Step 4: TEST
    # -----------------------------------------------------------------------
    def test(
        self,
        experiment_id: str,
        test_file: str,
        timeout_seconds: float = 60.0,
        supervised_by_human: bool = False,
        is_baseline_diagnostic: bool = False,
    ) -> Dict[str, Any]:
        """TEST — Execute approved allowlisted tests against candidate changes.
        
        If host OS-enforced sandboxing is unavailable, unattended execution of candidate code
        is disabled to prevent unauthorized filesystem access or key reading under the same user account.
        Safe diagnostics and human-supervised execution remain fully supported.
        """
        record = self.get_experiment_record(experiment_id)
        if not record:
            raise ValueError(f"Unknown experiment: {experiment_id}")
        self.policy.check_can_experiment()

        test_rel = self.policy.relative_posix(test_file)
        if not test_rel.startswith("tests/") or not test_rel.endswith(".py"):
            raise SecurityViolation(f"Allowlisted tests must be Python test files under tests/: {test_rel}")

        # Enforce rule: If OS-level sandboxing is unavailable, disable unattended execution of candidate code
        if not is_baseline_diagnostic and not self.policy.os_isolation_available and not supervised_by_human:
            record["final_outcome"] = "staged_pending_human_review"
            self.save_experiment_record(record)
            raise SecurityViolation(
                "Autonomous unattended execution of candidate code is disabled: "
                "OS-level sandbox isolation (restricted Windows user or container) is unavailable on this host. "
                "Python audit hooks and read-only attributes do not provide sufficient isolation under the same Windows user account. "
                "Candidate changes remain safely staged in isolation for manual human inspection or supervised execution."
            )

        stage_dir = Path(record["metadata"]["stage_dir"])
        stage_dir_resolved = str(stage_dir.resolve())
        root_resolved = str(self.workspace_root.resolve())

        # Pre-test integrity snapshot of production files & critical protected targets
        pre_test_hashes: Dict[str, str] = {}
        for rel in record["files_changed"]:
            p_file = self.workspace_root / rel
            if p_file.is_file():
                pre_test_hashes[rel] = self.policy.compute_sha256(p_file)

        critical_targets = [
            self.workspace_root / "app" / "agent" / "policies.py",
            self.workspace_root / "app" / "security" / "self_improvement_policy.py",
            self.workspace_root / "app" / "security" / "human_authority.py",
            self.workspace_root / "configs" / "autonomy.json",
        ]
        step3671 = self.workspace_root / STEP_3671_CHECKPOINT
        if step3671.is_file():
            critical_targets.append(step3671)

        for cf in critical_targets:
            if cf.is_file():
                pre_test_hashes[str(cf)] = self.policy.compute_sha256(cf)

        # 1. Enforce OS-level Read-Only lock on production target files and key controls
        locked_os_paths: List[Path] = []
        for rel_or_path in list(pre_test_hashes.keys()):
            p = Path(rel_or_path) if Path(rel_or_path).is_absolute() else (self.workspace_root / rel_or_path)
            if p.is_file():
                try:
                    os.chmod(str(p), stat.S_IREAD)
                    locked_os_paths.append(p)
                except Exception:
                    pass

        # Execute test: run pytest with PYTHONPATH pointing to staged dir first
        # so Python imports candidate changes from stage_dir
        python_exe = sys.executable
        env = dict(os.environ)
        current_pp = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = f"{stage_dir}{os.path.pathsep}{self.workspace_root}{os.path.pathsep}{current_pp}"
        env["AEXN_ISOLATED_WORKSPACE"] = "1"
        env["AEXN_FULL_ACCESS"] = "0"

        # CPython audit hook sandbox: intercept file writes, deletions, renames, subprocesses, network, registry, C FFI
        runner_script = f"""import sys
import pathlib
import os

stage_path = pathlib.Path({repr(stage_dir_resolved)}).resolve()

def _aexn_sandbox_hook(event, args):
    if event == 'open' and len(args) >= 2 and any(m in str(args[1]) for m in ('w', 'a', 'x', '+')):
        t_str = str(args[0]).lower()
        if t_str in ('nul', '\\\\.\\\\nul', '/dev/null') or t_str.endswith(('nul', 'null')):
            return
        target = pathlib.Path(str(args[0])).resolve()
        if not target.is_relative_to(stage_path):
            raise PermissionError(f'AEXN Sandbox Violation: Write to {{target}} is denied.')
    elif event in ('os.remove', 'os.unlink', 'os.rmdir'):
        target = pathlib.Path(str(args[0])).resolve()
        if not target.is_relative_to(stage_path):
            raise PermissionError(f'AEXN Sandbox Violation: Deletion of {{target}} is denied.')
    elif event in ('os.rename', 'os.replace'):
        src = pathlib.Path(str(args[0])).resolve()
        dst = pathlib.Path(str(args[1])).resolve()
        if not (src.is_relative_to(stage_path) and dst.is_relative_to(stage_path)):
            raise PermissionError('AEXN Sandbox Violation: Move/rename outside sandbox is denied.')
    elif event in ('subprocess.Popen', 'os.system', 'os.posix_spawn', 'os.spawnl', 'os.spawnv', 'os.spawnle', 'os.spawnve'):
        raise PermissionError(f'AEXN Sandbox Violation: Subprocess spawning ({{event}}) is denied.')
    elif event in ('socket.connect', 'socket.bind'):
        raise PermissionError('AEXN Sandbox Violation: Network access is denied.')
    elif event.startswith('winreg.'):
        raise PermissionError('AEXN Sandbox Violation: Windows Registry access is denied.')
    elif event == 'ctypes.call':
        raise PermissionError('AEXN Sandbox Violation: Low-level C FFI access is denied.')

sys.addaudithook(_aexn_sandbox_hook)
sys.path = [p for p in sys.path if p not in ('', '.', {repr(root_resolved)})]
sys.path.insert(0, {repr(root_resolved)})
sys.path.insert(0, {repr(stage_dir_resolved)})
import pytest
test_file_path = {repr(str((self.workspace_root / test_rel).resolve()))}
sys.exit(pytest.main([test_file_path, '-p', 'no:cacheprovider', '-o', 'pythonpath=', '--import-mode=importlib', '-q', '--tb=short']))
"""
        cmd = [python_exe, "-c", runner_script]

        t0 = time.perf_counter()
        ram_before = psutil.virtual_memory().available / (1024 * 1024)
        try:
            res = subprocess.run(
                cmd,
                env=env,
                cwd=stage_dir_resolved,  # Strictly confined inside experimental workspace!
                capture_output=True,
                text=True,
                timeout=timeout_seconds,
            )
            duration = time.perf_counter() - t0
            passed = res.returncode == 0
            output = res.stdout + "\n" + res.stderr
        except subprocess.TimeoutExpired:
            duration = time.perf_counter() - t0
            passed = False
            output = f"Test timed out after {timeout_seconds} seconds"
        finally:
            # Restore OS write permissions on non-protected files
            for p in locked_os_paths:
                try:
                    os.chmod(str(p), stat.S_IWRITE)
                except Exception:
                    pass

        ram_after = psutil.virtual_memory().available / (1024 * 1024)

        # Post-test integrity verification: detect any subprocess escape or production file touch
        for rel_or_path, orig_hash in pre_test_hashes.items():
            check_path = Path(rel_or_path) if Path(rel_or_path).is_absolute() else (self.workspace_root / rel_or_path)
            if not check_path.exists() or self.policy.compute_sha256(check_path) != orig_hash:
                logger.critical("Subprocess escape detected: %s was modified during test run!", check_path)
                self.rollback(experiment_id)
                raise SecurityViolation(
                    f"Subprocess escape detected: production file '{check_path}' was modified during test execution. "
                    "Experiment immediately rolled back and terminated."
                )

        result_entry = {
            "test_file": test_rel,
            "passed": passed,
            "exit_code": res.returncode if "res" in locals() else -1,
            "duration_seconds": duration,
            "ram_used_mb": max(0.0, ram_before - ram_after),
            "output_snippet": output[-2000:],
        }

        record["commands_executed"].append(" ".join(cmd))
        record["test_results"][test_rel] = result_entry
        record["final_outcome"] = "tested"
        self.save_experiment_record(record)
        return record

    # -----------------------------------------------------------------------
    # Step 5: EVALUATE
    # -----------------------------------------------------------------------
    def evaluate(
        self,
        experiment_id: str,
        baseline_test_results: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """EVALUATE — Compare results with baseline across all safety & quality metrics.

        Never assume lower loss or passing arbitrary tests means higher intelligence.
        Checks for regressions and rejects immediately if worse.
        """
        record = self.get_experiment_record(experiment_id)
        if not record:
            raise ValueError(f"Unknown experiment: {experiment_id}")
        self.policy.check_can_experiment()

        test_results = record.get("test_results", {})
        if not test_results:
            raise ValueError("No test results to evaluate")

        candidate_passed_all = all(t.get("passed") is True for t in test_results.values())
        regression_detected = False

        if baseline_test_results:
            for test_name, b_res in baseline_test_results.items():
                c_res = test_results.get(test_name)
                # If it passed in baseline but failed in candidate -> regression!
                if b_res.get("passed") is True and (not c_res or c_res.get("passed") is not True):
                    regression_detected = True
                    break

        improved = candidate_passed_all and not regression_detected

        eval_summary = {
            "all_tests_passed": candidate_passed_all,
            "regression_detected": regression_detected,
            "is_meaningful_improvement": improved,
            "metrics": {
                "total_tests_run": len(test_results),
                "passed_count": sum(1 for t in test_results.values() if t.get("passed")),
            },
        }

        record["metadata"]["evaluation"] = eval_summary

        if not improved:
            record["final_outcome"] = "rejected_no_improvement" if not regression_detected else "rejected_regression"
            # Auto-rollback isolated workspace
            self.rollback(experiment_id)
            record["rollback_status"] = "completed"
            logger.warning("Experiment %s rejected by evaluation (regression=%s)", experiment_id, regression_detected)
        else:
            record["final_outcome"] = "evaluated_passed"
            record["approval_status"] = "pending"

        self.save_experiment_record(record)
        return record

    # -----------------------------------------------------------------------
    # Step 6: REPORT
    # -----------------------------------------------------------------------
    def report(self, experiment_id: str) -> str:
        """REPORT — Generate a simple, comprehensive plain-English audit report."""
        record = self.get_experiment_record(experiment_id)
        if not record:
            return f"Unknown experiment: {experiment_id}"

        diffs = record["metadata"].get("candidate_diffs", {})
        evaluation = record["metadata"].get("evaluation", {})

        lines = [
            f"=== AEXN Experiment Report: {experiment_id} ===",
            f"Objective: {record.get('objective')}",
            f"Autonomy Level: LEVEL_{record.get('autonomy_level')}",
            f"Outcome: {record.get('final_outcome')}",
            f"Approval Status: {record.get('approval_status')}",
            f"Rollback Status: {record.get('rollback_status')}",
            "",
            "--- Evaluation Metrics ---",
            f"Tests Passed: {evaluation.get('all_tests_passed', False)}",
            f"Regression Detected: {evaluation.get('regression_detected', False)}",
            f"Meaningful Improvement: {evaluation.get('is_meaningful_improvement', False)}",
            "",
            "--- Files Changed in Experimental Workspace ---",
        ]
        for f in record.get("files_changed", []):
            lines.append(f"- {f}")

        if diffs:
            lines.append("\n--- Proposed Patch Diff ---")
            for f, diff in diffs.items():
                lines.append(f"File: {f}\n{diff}")

        lines.append("\nNote: Production files remain untouched until explicit human approval.")
        return "\n".join(lines)

    # -----------------------------------------------------------------------
    # Step 7: APPROVAL
    # -----------------------------------------------------------------------
    def approve(
        self,
        experiment_id: str,
        ticket: HumanApprovalTicket | Dict[str, Any],
        decided_by: str = "",
    ) -> bool:
        """APPROVAL — Wait for explicit human owner authorization ticket.

        Rejects untrusted model-generated inputs, self-approvals, or forged tickets.
        Ticket must be signed by the external HumanApprovalAuthority and bound to this change_hash.
        """
        if decided_by != "human":
            raise SecurityViolation("Permission denied: Self-approval or non-human approval is strictly prohibited")

        record = self.get_experiment_record(experiment_id)
        if not record:
            raise ValueError(f"Unknown experiment: {experiment_id}")
        if self.policy.is_stopped:
            raise SecurityViolation("System is stopped")

        # Verify change hash from actual candidate files currently staged in stage_dir
        stage_dir = Path(record["metadata"]["stage_dir"])
        staged_patches = {}
        for rel in record["files_changed"]:
            cand = stage_dir / rel
            if cand.is_file():
                staged_patches[rel] = cand.read_text(encoding="utf-8")
        current_change_hash = self.compute_change_hash(staged_patches)

        authority = self.human_authority
        if not authority.verify_ticket(ticket, expected_experiment_id=experiment_id, expected_change_hash=current_change_hash):
            raise SecurityViolation(
                "Permission denied: Invalid, forged, or mismatched HumanApprovalTicket. "
                "Autonomous self-approval is strictly forbidden."
            )

        if record.get("approval_status") == "approved":
            return True

        if record.get("final_outcome") not in ("evaluated_passed", "experimenting", "tested"):
            raise ValueError(f"Experiment {experiment_id} cannot be approved in state {record.get('final_outcome')}")

        record["approval_status"] = "approved"
        record["metadata"]["approved_by"] = "human"
        record["metadata"]["verified_ticket"] = ticket.to_dict() if hasattr(ticket, "to_dict") else dict(ticket)
        self.save_experiment_record(record)
        logger.info("Experiment %s approved by verified human ticket (hash=%s)", experiment_id, current_change_hash[:8])
        return True

    def reject(self, experiment_id: str, reason: str = "", decided_by: str = "human") -> bool:
        """Reject candidate experiment and trigger safe rollback."""
        record = self.get_experiment_record(experiment_id)
        if not record:
            return False

        record["approval_status"] = "rejected"
        record["final_outcome"] = "rejected_by_user"
        record["metadata"]["rejection_reason"] = reason
        self.save_experiment_record(record)
        self.rollback(experiment_id)
        logger.info("Experiment %s rejected by %s: %s", experiment_id, decided_by, reason)
        return True

    # -----------------------------------------------------------------------
    # Step 8: APPLY
    # -----------------------------------------------------------------------
    def apply(
        self,
        experiment_id: str,
        ticket: HumanApprovalTicket | Dict[str, Any],
        decided_by: str = "",
    ) -> Dict[str, Any]:
        """APPLY — Apply ONLY approved changes to production.

        Enforces verified human ticket, pre-apply backup, concurrent user edit validation, and rollback point.
        """
        if decided_by != "human":
            raise SecurityViolation("Applying changes to production strictly requires explicit human approval")

        record = self.get_experiment_record(experiment_id)
        if not record:
            raise ValueError(f"Unknown experiment: {experiment_id}")
        if self.policy.is_stopped:
            raise SecurityViolation("System is stopped")

        if record.get("approval_status") != "approved":
            raise SecurityViolation(f"Experiment {experiment_id} has not been approved by human owner")

        stage_dir = Path(record["metadata"]["stage_dir"])
        if not stage_dir.exists():
            raise FileNotFoundError(f"Staged candidate directory not found: {stage_dir}")

        # Re-verify that candidate patches in stage_dir still match ticket at apply time!
        staged_patches = {}
        for rel in record["files_changed"]:
            cand = stage_dir / rel
            if cand.is_file():
                staged_patches[rel] = cand.read_text(encoding="utf-8")
        current_change_hash = self.compute_change_hash(staged_patches)

        authority = self.human_authority
        if not authority.verify_ticket(ticket, expected_experiment_id=experiment_id, expected_change_hash=current_change_hash):
            raise SecurityViolation(
                "Permission denied: Staged candidate files were modified after human approval. "
                "Ticket does not match current change hash."
            )
        # Check concurrent changes against baseline manifest
        baseline_manifest = record["metadata"].get("baseline_manifest", {})
        for rel, info in baseline_manifest.items():
            dest = self.workspace_root / rel
            if info["exists"]:
                if not dest.is_file():
                    raise ValueError(f"Production file was deleted concurrently: {rel}")
                current_hash = self.policy.compute_sha256(dest)
                if current_hash != info["sha256"]:
                    raise ValueError(f"Production file {rel} changed concurrently; aborting apply")

        # Create safety rollback backup in .backups/
        backup_dir = self.backups_root / experiment_id
        backup_dir.mkdir(parents=True, exist_ok=True)
        backup_manifest = {}

        for rel in record["files_changed"]:
            src = self.workspace_root / rel
            if src.is_file():
                b_dest = backup_dir / rel
                b_dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, b_dest)
                backup_manifest[rel] = self.policy.compute_sha256(src)

        (backup_dir / "manifest.json").write_text(json.dumps(backup_manifest, indent=2), encoding="utf-8")
        record["rollback_status"] = "ready"

        # Apply candidate files
        applied_files = []
        for rel in record["files_changed"]:
            cand = stage_dir / rel
            if not cand.is_file():
                continue
            dest = self.workspace_root / rel
            self.policy.validate_write_permission(rel, is_experimental_workspace=True)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(cand, dest)
            applied_files.append(rel)

        record["final_outcome"] = "applied"
        record["metadata"]["applied_files"] = applied_files
        record["metadata"]["backup_dir"] = str(backup_dir)
        self.save_experiment_record(record)
        self.policy.unregister_active_experiment(experiment_id)

        # Cleanup isolated stage
        shutil.rmtree(stage_dir, ignore_errors=True)
        logger.info("Successfully applied %d files to production for experiment %s", len(applied_files), experiment_id)
        return record

    # -----------------------------------------------------------------------
    # Step 9: ROLLBACK
    # -----------------------------------------------------------------------
    def rollback(self, experiment_id: str) -> bool:
        """ROLLBACK — Restore previous state and verify restoration."""
        record = self.get_experiment_record(experiment_id)
        if not record:
            return False

        backup_dir_str = record.get("metadata", {}).get("backup_dir")
        stage_dir_str = record.get("metadata", {}).get("stage_dir")

        if stage_dir_str:
            shutil.rmtree(stage_dir_str, ignore_errors=True)

        if backup_dir_str and Path(backup_dir_str).exists():
            backup_dir = Path(backup_dir_str)
            manifest_file = backup_dir / "manifest.json"
            if manifest_file.exists():
                manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
                for rel, orig_hash in manifest.items():
                    b_file = backup_dir / rel
                    dest = self.workspace_root / rel
                    if b_file.is_file():
                        dest.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(b_file, dest)
                        # Verify restored hash
                        restored_hash = self.policy.compute_sha256(dest)
                        if restored_hash != orig_hash:
                            logger.error("Rollback verification failed for %s", rel)
                            record["rollback_status"] = "failed"
                            self.save_experiment_record(record)
                            return False

        record["rollback_status"] = "completed"
        if record.get("final_outcome") == "pending":
            record["final_outcome"] = "rolled_back"
        self.save_experiment_record(record)
        self.policy.unregister_active_experiment(experiment_id)
        logger.info("Rollback completed for experiment %s", experiment_id)
        return True

    # -----------------------------------------------------------------------
    # Emergency STOP
    # -----------------------------------------------------------------------
    def emergency_stop(self, reason: str = "User initiated emergency STOP") -> None:
        """Halt all actions, interrupt active experiments, preserve checkpoints."""
        self.policy.emergency_stop(reason)
        # Mark all active experiments as stopped
        with sqlite3.connect(str(self.db_path)) as conn:
            conn.execute(
                "UPDATE experiment_history SET final_outcome = 'stopped' WHERE final_outcome IN ('planned', 'inspected', 'experimenting', 'tested')"
            )
            conn.commit()
        # Clean isolated scratch directories safely while keeping production untouched
        logger.info("AEXN emergency stop complete. Production code untouched.")

    def resume(self, authorized_by: str = "", auth_token: str = "") -> None:
        """Resume system after emergency stop."""
        self.policy.resume(authorized_by=authorized_by, auth_token=auth_token)
