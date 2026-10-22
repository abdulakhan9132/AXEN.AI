"""
axen.tools package
==================
Exports ToolRegistry, ToolResult, calculate, inspect_file, fetch_url_content, read_document.
"""

from axen.tools.registry import ToolResult, BaseTool, ToolRegistry, default_registry
from axen.tools.calculator import calculate, extract_math_expression
from axen.tools.coding import inspect_file, list_project_files
from axen.tools.web import fetch_url_content, web_search
from axen.tools.documents import read_document

__all__ = [
    "ToolResult",
    "BaseTool",
    "ToolRegistry",
    "default_registry",
    "calculate",
    "extract_math_expression",
    "inspect_file",
    "list_project_files",
    "fetch_url_content",
    "web_search",
    "read_document",
]
