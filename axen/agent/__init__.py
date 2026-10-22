"""
axen.agent package
==================
Exports AgentController and SelfImprovementManager.
"""

from axen.agent.controller import AgentController, StageProposal
from axen.agent.self_improvement import (
    SelfImprovementManager,
    SecurityPolicyError,
    MAX_AUTONOMY_LEVEL,
)

__all__ = [
    "AgentController",
    "StageProposal",
    "SelfImprovementManager",
    "SecurityPolicyError",
    "MAX_AUTONOMY_LEVEL",
]
