"""
axen/core/router.py
===================
Internal Capability Router for AEXN AI.

Routes user queries to:
- Arithmetic → Safe AST Calculator
- Image Generation → Preserved Image Diffusion Pipeline
- Project Inspection / Coding → Controlled Workspace Coding Tools
- Web Research → Verified Web Tools
- Documents → Document Parser
- Controlled Self-Improvement → Level 2 Autonomous Agent Controller
- Conversation / Factual Answers → Native Neural Transformer or Verified Assistant Engine
"""

import re
from typing import Dict, Any, Optional, Tuple
from axen.tools.registry import default_registry
from axen.tools.calculator import calculate, extract_math_expression
from axen.image.adapter import image_adapter


class CapabilityRouter:
    """Classifies user intent and routes to verified capability handlers."""

    def __init__(self, neural_generator=None):
        self.neural_generator = neural_generator

    def is_arithmetic(self, query: str) -> bool:
        """Detect pure mathematical / arithmetic queries."""
        q = query.strip()
        # Look for math operators with numbers
        if re.search(r"\d+\s*[\+\-\*\/\^\%]\s*\d+", q):
            return True
        if re.match(r"^(?:what\s+is\s+|calculate\s+|evaluate\s+|solve\s+)?[\d\s\+\-\*\/\^\(\)\.]+\??$", q, re.IGNORECASE):
            # Must have at least one digit and operator
            return any(c.isdigit() for c in q) and any(c in "+-*/^%" for c in q)
        return False

    def is_image_request(self, query: str) -> bool:
        """Detect image generation prompts."""
        q = query.lower().strip()
        triggers = ["generate image", "draw ", "create an image", "picture of ", "paint ", "generate a picture", "make an image"]
        return any(q.startswith(t) or f" {t}" in q for t in triggers)

    def is_coding_request(self, query: str) -> bool:
        """Detect workspace inspection / code requests."""
        q = query.lower().strip()
        return any(kw in q for kw in ["inspect file", "show file", "list files", "project files", "view code"])

    def route(self, message: str) -> Tuple[str, Dict[str, Any]]:
        """
        Route message to appropriate capability.
        
        Returns:
            capability_name: str
            dispatch_args: Dict[str, Any]
        """
        msg = message.strip()

        # 1. Arithmetic check
        if self.is_arithmetic(msg):
            return "calculator", {"expression": msg}

        # 2. Image generation check
        if self.is_image_request(msg):
            # Extract clean prompt
            clean_prompt = re.sub(r"^(?:generate\s+(?:an?\s+)?image(?:\s+of)?|draw|paint|picture of)\s*", "", msg, flags=re.IGNORECASE).strip()
            return "image", {"prompt": clean_prompt or msg}

        # 3. Coding inspection check
        if self.is_coding_request(msg):
            return "coding", {"query": msg}

        # 4. Web research check
        if msg.lower().startswith("search web:") or msg.lower().startswith("browse "):
            url_or_q = msg.split(":", 1)[-1].strip()
            return "web", {"target": url_or_q}

        # 5. Default to assistant / neural conversation
        return "conversation", {"message": msg}
