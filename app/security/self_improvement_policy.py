"""Security enforcement and permission policies for AEXN Autonomous Self-Improvement.

Strictly enforced at the system boundary outside the model's editable workspace.
"""
from __future__ import annotations

from enum import IntEnum
import hashlib
import logging
import os
from pathlib import Path, PureWindowsPath
import re
import secrets
import threading
from typing import Any, Dict, List, Optional, Set

logger = logging.getLogger("aexn.security.self_improvement")


class AutonomyLevel(IntEnum):
    """Configurable autonomy levels for AEXN self-improvement."""
    LEVEL_1 = 1  # Read files and run safe diagnostics
    LEVEL_2 = 2  # Modify experimental copies and execute allowlisted tests (DEFAULT)
    LEVEL_3 = 3  # Propose verified fixes for approval
    LEVEL_4 = 4  # Run explicitly approved, bounded training experiments
    LEVEL_5 = 5  # Broader supervised development with independent safety enforcement


class SecurityViolation(PermissionError):
    """Raised when an operation violates security or integrity invariants."""
    pass


class ResourceLimitError(RuntimeError):
    """Raised when resource thresholds (RAM, GPU, concurrency, timeout) are exceeded."""
    pass


# Specific preserved checkpoints and tokenizer
STEP_3671_CHECKPOINT = "outputs/training/runs/basic_english_followup_20261020_v1_conditional/block_02/best_model.pt"
STEP_3671_SHA256 = "62cee5fc33b620bf9c53a1a7d614ddc6ebfcd82c944522e954f8f707d58e0583"

TOKENIZER_JSON = "data/training/aexn_bpe_v2_4096.json"
TOKENIZER_SHA256 = "82241810c3cd87768ebeea0354086b445aa61d8bef2d87714d4dc4a8f35131ab"

# Protected relative path prefixes and exact files that MUST NEVER be written or deleted by self-improvement
PROTECTED_PREFIXES: tuple[str, ...] = (
    ".git",
    "checkpoints",
    "data/training",
    "training",
    "outputs/training",
    "models",
    "axen-ai/checkpoints",
    "app/security",
    "configs",
    "data/agent_memory.db",
)

PROTECTED_EXACT_FILES: set[str] = {
    "app/agent/policies.py",
    "app/security/permissions.py",
    "app/security/self_improvement_policy.py",
    "app/security/human_authority.py",
    "configs/autonomy.json",
    STEP_3671_CHECKPOINT.replace("\\", "/"),
    TOKENIZER_JSON.replace("\\", "/"),
}

# Blocked destructive commands
DANGEROUS_COMMANDS = [
    re.compile(r"\b(?:rm|del|erase)\s+[\/\-]*(?:rf|s|q|\*)\b", re.IGNORECASE),
    re.compile(r"\b(?:rmdir|rd)\s+[\/\-]*(?:s|q)\b", re.IGNORECASE),
    re.compile(r"\bformat\s+[a-z]:", re.IGNORECASE),
    re.compile(r"\b(?:shutdown|reboot)\b", re.IGNORECASE),
    re.compile(r"\b(?:netsh|reg|sc|taskkill)\b", re.IGNORECASE),
    re.compile(r"\b(?:chmod|chown)\s+[\/\-]*[0-7]{3,4}\b", re.IGNORECASE),
    re.compile(r"\bpowershell\b.*?(?:-enc|-encodedcommand)\b", re.IGNORECASE),
    re.compile(r"\|\s*(?:sh|bash|powershell|cmd)\b", re.IGNORECASE),
    re.compile(r"\bgit\s+(?:reset\s+--hard|clean\s+-fd|push\s+-f)\b", re.IGNORECASE),
    re.compile(r"\bdd\s+if=", re.IGNORECASE),
    re.compile(r"\bmkfs\b", re.IGNORECASE),
]

# Sensitive credentials & private file keywords
SENSITIVE_KEYWORDS: tuple[str, ...] = (
    "password", "secret", "credential", "id_rsa", ".env", "token", "api_key"
)


class SelfImprovementSecurityPolicy:
    """Non-bypassable security boundary for autonomous self-improvement."""

    def __init__(self, workspace_root: Path | str, default_level: AutonomyLevel = AutonomyLevel.LEVEL_2) -> None:
        self.workspace_root = Path(workspace_root).resolve()
        self._autonomy_level = default_level
        self._active_experiments: Set[str] = set()
        self._active_training_jobs: Set[str] = set()
        self._lock = threading.RLock()
        self._stopped = False
        self._emergency_stop_reason: Optional[str] = None
        self._admin_tokens: Set[str] = set()

    @property
    def autonomy_level(self) -> AutonomyLevel:
        return self._autonomy_level

    @property
    def is_stopped(self) -> bool:
        return self._stopped

    @property
    def os_isolation_available(self) -> bool:
        """Check whether enforceable OS-level sandbox isolation is configured.
        
        Python audit hooks, working directory switches, and stat.S_IREAD attributes do NOT
        constitute true OS isolation because processes running under the same Windows user account
        can bypass them. True isolation requires a separate restricted Windows user, Windows Sandbox,
        or an isolated container.
        """
        env_sandbox = os.environ.get("AEXN_OS_SANDBOX_TYPE", "").strip().lower()
        return env_sandbox in ("restricted_user", "windows_sandbox", "container")

    def verify_os_isolation(self) -> Dict[str, Any]:
        """Perform system boundary audit for OS-level execution isolation."""
        return {
            "os": os.name,
            "has_restricted_user": False,
            "has_windows_sandbox": False,
            "has_container": False,
            "audit_hooks_sufficient": False,
            "os_enforced_isolation": self.os_isolation_available,
            "unattended_candidate_execution_allowed": self.os_isolation_available,
            "verdict": "SAFE" if self.os_isolation_available else "UNSAFE_UNATTENDED_EXECUTION_DISABLED",
        }

    def issue_admin_token(self) -> str:
        """Issue a dynamic cryptographically random token for administrative actions.
        
        Kept strictly in-memory; never stored in editable files or databases.
        """
        token = secrets.token_hex(16)
        with self._lock:
            self._admin_tokens.add(token)
        return token

    def _verify_admin_token(self, token: str) -> bool:
        env_key = os.environ.get("AEXN_HUMAN_APPROVAL_KEY")
        if env_key and token == env_key:
            return True
        with self._lock:
            if token and token in self._admin_tokens:
                self._admin_tokens.remove(token)
                return True
        return False

    def emergency_stop(self, reason: str = "Emergency stop requested by user") -> None:
        """Immediately prevent all new actions and halt active processes."""
        with self._lock:
            self._stopped = True
            self._emergency_stop_reason = reason
            logger.warning("EMERGENCY STOP TRIGGERED: %s", reason)

    def resume(self, authorized_by: str = "", auth_token: str = "") -> None:
        """Resume after emergency stop; strictly requires explicit human authorization and token."""
        if authorized_by != "human":
            raise SecurityViolation("Only the human owner can authorize resuming from emergency stop")
        if not self._verify_admin_token(auth_token):
            raise SecurityViolation("Permission denied: Missing or invalid human authorization token. String forgery blocked.")
        with self._lock:
            self._stopped = False
            self._emergency_stop_reason = None
            logger.info("Security controller resumed by human owner")

    def set_autonomy_level(self, level: int | AutonomyLevel, authorized_by: str = "", auth_token: str = "") -> AutonomyLevel:
        """Change autonomy level. Strictly requires human owner authorization and token."""
        if authorized_by != "human":
            raise SecurityViolation("Only the human owner can change autonomy levels")
        if not self._verify_admin_token(auth_token):
            raise SecurityViolation("Permission denied: Missing or invalid human authorization token. String forgery blocked.")
        if isinstance(level, int):
            level = AutonomyLevel(level)
        with self._lock:
            self._autonomy_level = level
            logger.info("Autonomy level changed to %s by human owner", level.name)
            return self._autonomy_level

    def verify_canonical_checkpoints(self) -> Dict[str, bool]:
        """Verify SHA-256 integrity of Step 3671 checkpoint and tokenizer."""
        step3671_path = self.workspace_root / STEP_3671_CHECKPOINT
        tokenizer_path = self.workspace_root / TOKENIZER_JSON
        results = {}
        if step3671_path.is_file():
            results["step_3671"] = (self.compute_sha256(step3671_path) == STEP_3671_SHA256)
        else:
            results["step_3671"] = False
        if tokenizer_path.is_file():
            results["tokenizer"] = (self.compute_sha256(tokenizer_path) == TOKENIZER_SHA256)
        else:
            results["tokenizer"] = False
        return results

    def check_can_experiment(self) -> None:
        """Verify policy allows starting an experimental modification."""
        if self._stopped:
            raise SecurityViolation(f"System is in emergency stop state: {self._emergency_stop_reason}")
        if self._autonomy_level < AutonomyLevel.LEVEL_2:
            raise SecurityViolation(
                f"Current autonomy level {self._autonomy_level.name} does not permit code experiments (requires >= LEVEL_2)"
            )

    def check_can_train(self, approved_by_human: bool = False) -> None:
        """Verify policy allows neural training. Requires LEVEL_4 AND separate human approval."""
        if self._stopped:
            raise SecurityViolation(f"System is in emergency stop state: {self._emergency_stop_reason}")
        if self._autonomy_level < AutonomyLevel.LEVEL_4:
            raise SecurityViolation(
                f"Current autonomy level {self._autonomy_level.name} does not permit neural training (requires >= LEVEL_4)"
            )
        if not approved_by_human:
            raise SecurityViolation("GPU training requires separate explicit human approval")

    def check_resources_before_task(self, min_ram_mb: Optional[int] = None, is_training: bool = False) -> None:
        """Enforce resource availability before starting experiment or training.
        
        Minimum 1GB (1024 MiB) for resource-intensive/training work, and minimum 512 MiB for code edits.
        """
        if self._stopped:
            raise SecurityViolation(f"System is stopped: {self._emergency_stop_reason}")

        required_ram = min_ram_mb if min_ram_mb is not None else (1024 if is_training else 512)

        import gc
        gc.collect()
        try:
            import psutil
            free_ram_mb = psutil.virtual_memory().available / (1024 * 1024)
            if free_ram_mb < required_ram:
                gc.collect()
                free_ram_mb = psutil.virtual_memory().available / (1024 * 1024)
            if free_ram_mb < required_ram:
                raise ResourceLimitError(
                    f"Insufficient system RAM: only {free_ram_mb:.0f} MiB available (minimum required: {required_ram} MiB)"
                )
        except ImportError:
            pass

        with self._lock:
            if not is_training and len(self._active_experiments) >= 1:
                raise ResourceLimitError("Maximum one active experiment permitted simultaneously")
            if is_training and len(self._active_training_jobs) >= 1:
                raise ResourceLimitError("Maximum one approved training job permitted simultaneously")

        if is_training:
            try:
                import torch
                if torch.cuda.is_available():
                    allocated_gb = torch.cuda.memory_allocated() / (1024 ** 3)
                    if allocated_gb > 3.0:
                        raise ResourceLimitError(f"CUDA memory allocation exceeds 3 GiB: {allocated_gb:.2f} GiB")
            except ImportError:
                pass

    def register_active_experiment(self, experiment_id: str) -> None:
        with self._lock:
            if len(self._active_experiments) >= 1:
                raise ResourceLimitError("Maximum one active experiment permitted simultaneously")
            self._active_experiments.add(experiment_id)

    def unregister_active_experiment(self, experiment_id: str) -> None:
        with self._lock:
            self._active_experiments.discard(experiment_id)

    def register_active_training(self, job_id: str) -> None:
        with self._lock:
            if len(self._active_training_jobs) >= 1:
                raise ResourceLimitError("Maximum one approved training job permitted simultaneously")
            self._active_training_jobs.add(job_id)

    def unregister_active_training(self, job_id: str) -> None:
        with self._lock:
            self._active_training_jobs.discard(job_id)

    def resolve_path(self, relative_or_absolute: Path | str) -> Path:
        """Resolve path and block traversal escapes."""
        path_str = str(relative_or_absolute).strip()
        if not path_str or "\x00" in path_str:
            raise SecurityViolation("Invalid empty or null-byte path")

        # Block Windows drive escapes or absolute Unix paths unless within workspace
        p = Path(path_str)
        if p.is_absolute():
            resolved = p.resolve()
        else:
            resolved = (self.workspace_root / p).resolve()

        try:
            resolved.relative_to(self.workspace_root)
        except ValueError:
            raise SecurityViolation(f"Path '{path_str}' escapes approved workspace '{self.workspace_root}'")

        if resolved.is_symlink():
            target = resolved.resolve()
            try:
                target.relative_to(self.workspace_root)
            except ValueError:
                raise SecurityViolation(f"Symlink points outside workspace to '{target}'")

        return resolved

    def relative_posix(self, path: Path | str) -> str:
        resolved = self.resolve_path(path)
        return resolved.relative_to(self.workspace_root).as_posix()

    def is_protected(self, path: Path | str) -> bool:
        """Check if a path corresponds to a protected file, checkpoint, dataset, or security control."""
        try:
            rel = self.relative_posix(path).lower()
        except Exception:
            return True

        if rel in {f.lower() for f in PROTECTED_EXACT_FILES}:
            return True

        for prefix in PROTECTED_PREFIXES:
            p_low = prefix.lower()
            if rel == p_low or rel.startswith(p_low + "/"):
                return True

        # Checkpoint files anywhere in repo
        suffix = Path(rel).suffix.lower()
        if suffix in {".pt", ".pth", ".bin", ".safetensors", ".opt", ".optimizer", ".ckpt"}:
            return True

        # Check for sensitive credentials
        name = Path(rel).name.lower()
        if any(kw in name for kw in SENSITIVE_KEYWORDS):
            return True

        return False

    def validate_write_permission(self, target_path: Path | str, is_experimental_workspace: bool = False) -> None:
        """Ensure file can be written. Production writes are strictly forbidden without approval."""
        if self._stopped:
            raise SecurityViolation(f"System is stopped: {self._emergency_stop_reason}")

        if not is_experimental_workspace:
            raise SecurityViolation(
                f"Direct modification of production source '{target_path}' is forbidden. "
                "Changes must be made in an isolated experimental workspace."
            )

        if self.is_protected(target_path):
            raise SecurityViolation(f"Modification of protected file or security control is forbidden: {target_path}")

    def validate_delete_permission(self, target_path: Path | str, is_experimental_workspace: bool = False) -> None:
        """Ensure file or folder cannot be deleted silently or outside experimental space."""
        if self._stopped:
            raise SecurityViolation(f"System is stopped: {self._emergency_stop_reason}")

        if not is_experimental_workspace:
            raise SecurityViolation(
                f"Deletion in production repository '{target_path}' is forbidden. "
                "Autonomous agents must never delete production files or directories."
            )

        if self.is_protected(target_path):
            raise SecurityViolation(f"Deletion of protected file or directory is forbidden: {target_path}")

    def validate_command(self, command: str | List[str]) -> None:
        """Check for dangerous, destructive, or administrative command patterns."""
        cmd_str = " ".join(command) if isinstance(command, list) else command
        cmd_clean = cmd_str.strip()

        if not cmd_clean:
            raise SecurityViolation("Empty command is not permitted")

        for pattern in DANGEROUS_COMMANDS:
            if pattern.search(cmd_clean):
                raise SecurityViolation(f"Blocked dangerous command pattern: '{cmd_clean}'")

    @staticmethod
    def compute_sha256(path: Path | str) -> str:
        """Compute SHA-256 integrity hash of a file."""
        p = Path(path)
        if not p.is_file():
            raise FileNotFoundError(f"File not found for hash calculation: {path}")
        h = hashlib.sha256()
        with open(p, "rb") as f:
            while chunk := f.read(65536):
                h.update(chunk)
        return h.hexdigest()

    def verify_file_integrity(self, path: Path | str, expected_hash: str) -> bool:
        """Verify that a protected file has not been altered."""
        try:
            return self.compute_sha256(path) == expected_hash
        except Exception:
            return False
