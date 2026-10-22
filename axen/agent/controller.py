"""
axen/agent/controller.py
========================
Controlled Agent Workflow Controller for AEXN AI.

Executes the formal verified cycle:
PLAN → INSPECT → PROPOSE → STAGE → VERIFY → REPORT

Enforces:
- Strict Level 2 Autonomy (Human Approval Required).
- Safe isolation for candidate modifications.
"""

from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path
import time
from typing import Dict, Any, List, Optional
from axen.tools.registry import default_registry


@dataclass
class StageProposal:
    task_id: str
    target_file: str
    proposed_content: str
    reason: str
    checksum: str
    verified: bool = False
    verification_notes: str = ""


class AgentController:
    """Orchestrates PLAN → INSPECT → PROPOSE → STAGE → VERIFY → REPORT workflow."""

    def __init__(self, workspace_root: Optional[Path] = None):
        self.workspace_root = (workspace_root or Path.cwd()).resolve()
        self.staging_dir = self.workspace_root / ".staged_proposals"
        self.staging_dir.mkdir(parents=True, exist_ok=True)
        self.history: List[Dict[str, Any]] = []

    def plan(self, objective: str) -> Dict[str, Any]:
        """Establish task scope, constraints, and success criteria."""
        plan_id = f"plan_{int(time.time())}_{hashlib.md5(objective.encode()).hexdigest()[:6]}"
        record = {
            "stage": "PLAN",
            "plan_id": plan_id,
            "objective": objective,
            "autonomy_level": 2,
            "requires_human_approval": True,
            "timestamp": time.time(),
        }
        self.history.append(record)
        return record

    def inspect(self, filepath: str) -> Dict[str, Any]:
        """Read and inspect workspace target file."""
        res = default_registry.execute("inspect_file", filepath=filepath)
        record = {
            "stage": "INSPECT",
            "filepath": filepath,
            "success": res.success,
            "length": len(res.output) if res.success else 0,
            "error": res.error,
        }
        self.history.append(record)
        return record

    def propose(self, target_file: str, proposed_content: str, reason: str) -> StageProposal:
        """Create a candidate code proposal."""
        checksum = hashlib.sha256(proposed_content.encode("utf-8")).hexdigest()
        task_id = f"prop_{int(time.time())}_{checksum[:8]}"
        proposal = StageProposal(
            task_id=task_id,
            target_file=target_file,
            proposed_content=proposed_content,
            reason=reason,
            checksum=checksum,
        )
        self.history.append({
            "stage": "PROPOSE",
            "task_id": task_id,
            "target_file": target_file,
            "checksum": checksum,
            "reason": reason,
        })
        return proposal

    def stage(self, proposal: StageProposal) -> Path:
        """Stage proposed change in isolated staging directory."""
        staged_file = self.staging_dir / f"{proposal.task_id}_{Path(proposal.target_file).name}"
        with open(staged_file, "w", encoding="utf-8") as f:
            f.write(proposal.proposed_content)
        self.history.append({
            "stage": "STAGE",
            "task_id": proposal.task_id,
            "staged_path": str(staged_file),
        })
        return staged_file

    def verify(self, proposal: StageProposal, staged_path: Path) -> bool:
        """Verify candidate code syntax and AST integrity."""
        try:
            with open(staged_path, "r", encoding="utf-8") as f:
                content = f.read()
            if staged_path.suffix == ".py":
                import ast
                ast.parse(content)
            elif staged_path.suffix == ".json":
                json.loads(content)
            proposal.verified = True
            proposal.verification_notes = "Syntax and AST verification passed cleanly."
        except Exception as e:
            proposal.verified = False
            proposal.verification_notes = f"Verification failed: {e}"

        self.history.append({
            "stage": "VERIFY",
            "task_id": proposal.task_id,
            "verified": proposal.verified,
            "notes": proposal.verification_notes,
        })
        return proposal.verified

    def report(self, proposal: StageProposal) -> Dict[str, Any]:
        """Generate final review report for Human Approval."""
        report_data = {
            "stage": "REPORT",
            "task_id": proposal.task_id,
            "target_file": proposal.target_file,
            "verified": proposal.verified,
            "notes": proposal.verification_notes,
            "checksum": proposal.checksum,
            "action_required": "Human Approval Required to Deploy (Autonomy Level 2)",
            "approval_status": "PENDING_HUMAN_APPROVAL",
        }
        self.history.append(report_data)
        return report_data
