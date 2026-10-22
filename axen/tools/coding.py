"""
axen/tools/coding.py
====================
Controlled Project Inspection and Coding Tool for AEXN AI.

Security:
- Path-traversal protection: all inspected paths must reside strictly within the workspace root.
- Read-only inspection and proposal staging; no unrestricted OS command execution.
"""

import os
from pathlib import Path
from typing import Dict, Any, List, Optional
from axen.tools.registry import ToolResult, default_registry

WORKSPACE_ROOT = Path.cwd().resolve()


def _is_safe_path(target_path: Path) -> bool:
    """Ensure path resolves strictly within the workspace."""
    try:
        resolved = target_path.resolve()
        return resolved == WORKSPACE_ROOT or WORKSPACE_ROOT in resolved.parents
    except Exception:
        return False


def inspect_file(filepath: str, max_lines: int = 100) -> ToolResult:
    """Safely inspect a source code file within the workspace."""
    target = (WORKSPACE_ROOT / filepath).resolve()
    if not _is_safe_path(target):
        return ToolResult(success=False, output="Access denied: path is outside the project workspace.", error="PermissionDenied")

    if not target.exists() or not target.is_file():
        return ToolResult(success=False, output=f"File not found: {filepath}", error="FileNotFound")

    try:
        with open(target, "r", encoding="utf-8", errors="replace") as f:
            lines = [f.readline() for _ in range(max_lines)]
            content = "".join(lines)
        return ToolResult(
            success=True,
            output=content,
            data={"filepath": filepath, "line_count": len(lines)},
        )
    except Exception as e:
        return ToolResult(success=False, output=f"Failed to read file: {e}", error=str(e))


def list_project_files(subdirectory: str = "") -> ToolResult:
    """List files in a controlled project subdirectory."""
    target = (WORKSPACE_ROOT / subdirectory).resolve()
    if not _is_safe_path(target):
        return ToolResult(success=False, output="Access denied: path is outside project workspace.", error="PermissionDenied")

    if not target.exists() or not target.is_dir():
        return ToolResult(success=False, output=f"Directory not found: {subdirectory}", error="DirNotFound")

    try:
        entries = []
        for entry in os.listdir(target):
            if entry in [".git", ".venv", "node_modules", "__pycache__"]:
                continue
            p = target / entry
            entries.append({
                "name": entry,
                "is_dir": p.is_dir(),
                "size_bytes": p.stat().st_size if p.is_file() else None,
            })
        return ToolResult(
            success=True,
            output=f"Found {len(entries)} items in {subdirectory or '.'}",
            data={"entries": entries, "count": len(entries)},
        )
    except Exception as e:
        return ToolResult(success=False, output=f"Failed to list directory: {e}", error=str(e))


# Register tools
default_registry.register(
    name="inspect_file",
    description="Inspect source code files within the project workspace safely.",
    handler=inspect_file,
    permissions=["read_file"],
)

default_registry.register(
    name="list_project_files",
    description="List files in a project workspace directory.",
    handler=list_project_files,
    permissions=["list_dir"],
)
