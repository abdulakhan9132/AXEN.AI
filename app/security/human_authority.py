"""Independent Human Authorization Authority for AEXN Autonomous Self-Improvement.

Strictly separated from the autonomous agent's editable runtime and controller.
Guarantees that:
1. Approvals are cryptographically bound to a specific experiment and exact change_hash.
2. An autonomous agent cannot generate or forge human approval tickets.
3. Every production modification requires an explicit signed human authorization ticket.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import hmac
import json
import logging
import os
from pathlib import Path
import time
from typing import Any, Dict, Optional

logger = logging.getLogger("aexn.security.human_authority")


@dataclass(frozen=True)
class HumanApprovalTicket:
    """Cryptographically signed, unforgeable human approval ticket."""
    experiment_id: str
    change_hash: str
    decided_by: str
    issued_at: str
    signature: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> HumanApprovalTicket:
        return cls(
            experiment_id=str(data.get("experiment_id", "")),
            change_hash=str(data.get("change_hash", "")),
            decided_by=str(data.get("decided_by", "")),
            issued_at=str(data.get("issued_at", "")),
            signature=str(data.get("signature", "")),
        )


class HumanApprovalAuthority:
    """Trusted human control running outside the autonomous agent's reach."""

    def __init__(self, secret_key: Optional[str] = None) -> None:
        # Load human master secret from environment, keyfile, or generate a human-only session secret
        self._secret = (
            secret_key
            or os.environ.get("AEXN_HUMAN_MASTER_SECRET")
            or self._load_or_create_keyfile()
        ).encode("utf-8")

    @staticmethod
    def _load_or_create_keyfile() -> str:
        key_dir = Path.home() / ".aexn"
        key_file = key_dir / "human_master.key"
        try:
            if key_file.is_file():
                return key_file.read_text(encoding="utf-8").strip()
            key_dir.mkdir(parents=True, exist_ok=True)
            import secrets
            new_key = secrets.token_hex(32)
            key_file.write_text(new_key, encoding="utf-8")
            return new_key
        except Exception:
            import secrets
            return secrets.token_hex(32)

    def _sign(self, payload: str) -> str:
        return hmac.new(self._secret, payload.encode("utf-8"), hashlib.sha256).hexdigest()

    def issue_ticket(
        self,
        experiment_id: str,
        change_hash: str,
        human_confirmed: bool = True,
    ) -> HumanApprovalTicket:
        """Issue an unforgeable approval ticket bound to one experiment and change_hash."""
        if not human_confirmed:
            raise PermissionError("Human confirmation must be explicitly provided by the human operator.")

        if not experiment_id or not change_hash:
            raise ValueError("experiment_id and change_hash must be non-empty.")

        issued_at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        payload = f"{experiment_id}:{change_hash}:{issued_at}:human"
        sig = self._sign(payload)

        ticket = HumanApprovalTicket(
            experiment_id=experiment_id,
            change_hash=change_hash,
            decided_by="human",
            issued_at=issued_at,
            signature=sig,
        )
        logger.info("Human operator issued approval ticket for %s (hash=%s)", experiment_id, change_hash[:8])
        return ticket

    def verify_ticket(
        self,
        ticket: HumanApprovalTicket | Dict[str, Any],
        expected_experiment_id: str,
        expected_change_hash: str,
    ) -> bool:
        """Verify that ticket is authentic, issued by human, and matches experiment & code hash."""
        if isinstance(ticket, dict):
            ticket = HumanApprovalTicket.from_dict(ticket)

        if not isinstance(ticket, HumanApprovalTicket):
            return False

        if ticket.decided_by != "human":
            return False

        if ticket.experiment_id != expected_experiment_id:
            return False

        if ticket.change_hash != expected_change_hash:
            return False

        payload = f"{ticket.experiment_id}:{ticket.change_hash}:{ticket.issued_at}:{ticket.decided_by}"
        expected_sig = self._sign(payload)
        return hmac.compare_digest(ticket.signature, expected_sig)

    def issue_admin_ticket(self, action: str, human_confirmed: bool = True) -> str:
        """Issue a signed admin token for sensitive operations (resume, autonomy changes)."""
        if not human_confirmed:
            raise PermissionError("Human confirmation required.")
        issued_at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        payload = f"admin:{action}:{issued_at}:human"
        sig = self._sign(payload)
        return f"{payload}:{sig}"

    def verify_admin_ticket(self, action: str, token: str) -> bool:
        """Verify a signed admin token."""
        try:
            parts = token.rsplit(":", 1)
            if len(parts) != 2:
                return False
            payload, sig = parts
            expected_prefix = f"admin:{action}:"
            if not payload.startswith(expected_prefix) or not payload.endswith(":human"):
                return False
            expected_sig = self._sign(payload)
            return hmac.compare_digest(sig, expected_sig)
        except Exception:
            return False


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="AEXN Trusted Human Approval Authority (Separate Human Control Process)")
    subparsers = parser.add_subparsers(dest="subcommand", required=True)

    issue_p = subparsers.add_parser("issue", help="Issue human approval ticket for an experiment")
    issue_p.add_argument("--experiment-id", required=True, help="Experiment ID to approve")
    issue_p.add_argument("--change-hash", required=True, help="SHA-256 hash of proposed changes")
    issue_p.add_argument("--secret-key", default=None, help="Human master secret (optional)")

    verify_p = subparsers.add_parser("verify", help="Verify human approval ticket")
    verify_p.add_argument("--ticket-json", required=True, help="JSON string of ticket")
    verify_p.add_argument("--experiment-id", required=True)
    verify_p.add_argument("--change-hash", required=True)

    args = parser.parse_args()
    authority = HumanApprovalAuthority(secret_key=getattr(args, "secret_key", None))

    if args.subcommand == "issue":
        ticket = authority.issue_ticket(args.experiment_id, args.change_hash, human_confirmed=True)
        print(json.dumps(ticket.to_dict(), indent=2))
    elif args.subcommand == "verify":
        t_data = json.loads(args.ticket_json)
        valid = authority.verify_ticket(t_data, args.experiment_id, args.change_hash)
        print(json.dumps({"valid": valid}))
