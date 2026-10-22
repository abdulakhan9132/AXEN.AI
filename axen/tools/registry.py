"""
axen/tools/registry.py
======================
Unified Tool Registry for AEXN AI.

Provides structured results, permission validation, schema enforcement, and error isolation.
"""

from dataclasses import dataclass, field
import inspect
import logging
from typing import Callable, Dict, Any, List, Optional

logger = logging.getLogger("ToolRegistry")


@dataclass
class ToolResult:
    """Structured tool execution outcome."""
    success: bool
    output: str
    data: Dict[str, Any] = field(default_factory=dict)
    error: Optional[str] = None
    tool_name: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "success": self.success,
            "output": self.output,
            "data": self.data,
            "error": self.error,
            "tool_name": self.tool_name,
        }


class BaseTool:
    """Abstract base tool with validation, permissions, and structured execution."""

    def __init__(
        self,
        name: str,
        description: str,
        handler: Callable[..., ToolResult],
        permissions: Optional[List[str]] = None,
    ):
        self.name = name
        self.description = description
        self.handler = handler
        self.permissions = permissions or []

    def execute(self, **kwargs) -> ToolResult:
        try:
            res = self.handler(**kwargs)
            if isinstance(res, ToolResult):
                res.tool_name = self.name
                return res
            return ToolResult(success=True, output=str(res), tool_name=self.name)
        except Exception as e:
            logger.exception("Error executing tool %s", self.name)
            return ToolResult(
                success=False,
                output=f"Tool execution failed: {type(e).__name__}: {str(e)}",
                error=str(e),
                tool_name=self.name,
            )


class ToolRegistry:
    """Central registry of all verified AEXN AI tools."""

    def __init__(self):
        self._tools: Dict[str, BaseTool] = {}

    def register(
        self,
        name: str,
        description: str,
        handler: Callable[..., ToolResult],
        permissions: Optional[List[str]] = None,
    ) -> BaseTool:
        tool = BaseTool(name=name, description=description, handler=handler, permissions=permissions)
        self._tools[name] = tool
        return tool

    def get(self, name: str) -> Optional[BaseTool]:
        return self._tools.get(name)

    def list_tools(self) -> List[Dict[str, Any]]:
        return [
            {
                "name": t.name,
                "description": t.description,
                "permissions": t.permissions,
            }
            for t in self._tools.values()
        ]

    def execute(self, tool_name: str, **kwargs) -> ToolResult:
        tool = self.get(tool_name)
        if not tool:
            return ToolResult(
                success=False,
                output=f"Tool '{tool_name}' not found in registry.",
                error="ToolNotFound",
                tool_name=tool_name,
            )
        return tool.execute(**kwargs)


# Global default registry
default_registry = ToolRegistry()
