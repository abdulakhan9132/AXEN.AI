"""
axen/tools/documents.py
=======================
Local Document Processing Tool for AEXN AI.

Supported formats:
- Plain text (.txt)
- Markdown (.md)
- JSON (.json, .jsonl)
- CSV (.csv)
- Python source (.py)
- YAML (.yaml, .yml)
"""

import json
from pathlib import Path
from typing import Dict, Any, Optional
from axen.tools.registry import ToolResult, default_registry

SUPPORTED_EXTENSIONS = {".txt", ".md", ".json", ".jsonl", ".csv", ".py", ".yaml", ".yml"}
WORKSPACE_ROOT = Path.cwd().resolve()


def read_document(filepath: str, max_chars: int = 10000) -> ToolResult:
    """Read and parse supported local text/structured document."""
    target = (WORKSPACE_ROOT / filepath).resolve()
    try:
        if target != WORKSPACE_ROOT and WORKSPACE_ROOT not in target.parents:
            return ToolResult(success=False, output="Access denied: outside workspace", error="PermissionDenied")
    except Exception:
        return ToolResult(success=False, output="Invalid path resolution", error="InvalidPath")

    if not target.exists():
        return ToolResult(success=False, output=f"Document not found: {filepath}", error="FileNotFound")

    ext = target.suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        return ToolResult(
            success=False,
            output=f"Unsupported document format '{ext}'. Supported formats: {sorted(SUPPORTED_EXTENSIONS)}",
            error="UnsupportedFormat",
        )

    try:
        with open(target, "r", encoding="utf-8", errors="replace") as f:
            content = f.read(max_chars)

        data = {"filepath": filepath, "extension": ext, "length": len(content)}
        if ext == ".json":
            try:
                data["parsed_json"] = json.loads(content)
            except Exception:
                pass

        return ToolResult(
            success=True,
            output=content,
            data=data,
        )
    except Exception as e:
        return ToolResult(success=False, output=f"Failed to read document: {e}", error=str(e))


default_registry.register(
    name="read_document",
    description="Read and parse local documents (.txt, .md, .json, .csv, .py, .yaml).",
    handler=read_document,
    permissions=["read_document"],
)
