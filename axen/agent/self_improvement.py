"""
axen/agent/self_improvement.py
==============================
Controlled Self-Improvement Security Policy & Authority Boundary for AEXN AI.

Security Guarantees:
- Strictly Level 2 Autonomy Maximum: No autonomous production deployment without human sign-off.
- No unattended execution of untrusted candidate code.
- No autonomous GPU training runs without explicit user approval.
- No self-approval: The agent cannot sign or approve its own staged proposals.
- No unrestricted deletion of workspace files.
- Preserves experiment history and rollback archives.
- NOTE: Python audit hooks or working directory changes do NOT constitute an OS security sandbox.
"""

import hmac
import hashlib
import json
import logging
from pathlib import Path
import shutil
import time
from typing import Dict, Any, Optional

logger = logging.getLogger("SelfImprovementPolicy")

MAX_AUTONOMY_LEVEL = 2


class SecurityPolicyError(PermissionError):
    """Raised when an operation violates Level 2 Autonomy or human approval constraints."""
    pass


class SelfImprovementManager:
    """Manages candidate evaluation, isolated staging, and strict human authorization."""

    def __init__(self, workspace_root: Optional[Path] = None, approval_secret: Optional[str] = None):
        self.workspace_root = (workspace_root or Path.cwd()).resolve()
        self.archive_dir = self.workspace_root / ".backups" / "self_improvement"
        self.archive_dir.mkdir(parents=True, exist_ok=True)
        self.autonomy_level = 2
        self._approval_secret = approval_secret

    def check_autonomy_level(self) -> int:
        """Return and enforce maximum Level 2 Autonomy."""
        if self.autonomy_level > MAX_AUTONOMY_LEVEL:
            self.autonomy_level = MAX_AUTONOMY_LEVEL
        return self.autonomy_level

    def assert_can_inspect(self, target_path: Path) -> None:
        """Allow read-only inspection within workspace."""
        try:
            resolved = target_path.resolve()
            if resolved != self.workspace_root and self.workspace_root not in resolved.parents:
                raise SecurityPolicyError(f"Inspection outside workspace denied: {target_path}")
        except Exception as e:
            raise SecurityPolicyError(f"Invalid path check: {e}")

    def verify_human_approval(self, task_id: str, signature: str) -> bool:
        """Verify explicit external human authorization for deploying a change."""
        if not signature or not self._approval_secret:
            return False
        expected = hmac.new(
            self._approval_secret.encode("utf-8"),
            task_id.encode("utf-8"),
            hashlib.sha256,
        ).hexdigest()
        return hmac.compare_digest(expected, signature)

    def apply_staged_change(
        self,
        staged_path: Path,
        target_path: Path,
        human_approval_signature: Optional[str] = None,
    ) -> bool:
        """
        Deploy staged modification strictly subject to human authorization.
        """
        self.assert_can_inspect(target_path)

        # Level 2 Autonomy gate: Human approval mandatory
        if not human_approval_signature or not self.verify_human_approval(staged_path.name, human_approval_signature):
            raise SecurityPolicyError(
                "Human approval signature required to deploy candidate code (Autonomy Level 2). "
                "Agent self-approval is forbidden."
            )

        # Create rollback backup before applying
        if target_path.exists():
            timestamp = int(time.time())
            backup_copy = self.archive_dir / f"{target_path.name}.{timestamp}.bak"
            shutil.copy2(target_path, backup_copy)

        # Deploy change
        shutil.copy2(staged_path, target_path)
        logger.info("Human-approved candidate deployed from %s to %s", staged_path, target_path)
        return True
