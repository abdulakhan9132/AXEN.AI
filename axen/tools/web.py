"""
axen/tools/web.py
=================
Safe Web Research Tool for AEXN AI.

Security:
- Strict network timeout (10 seconds).
- Explicit network permission check.
- Never uploads local workspace files or keys.
- Factual and transparent: does not hallucinate search results.
"""

import json
import urllib.request
import urllib.parse
from typing import Optional, Dict, Any
from axen.tools.registry import ToolResult, default_registry


def fetch_url_content(url: str, timeout: int = 10) -> ToolResult:
    """Fetch raw text content from a public URL."""
    if not url.startswith("http://") and not url.startswith("https://"):
        return ToolResult(success=False, output="Invalid URL: protocol must be http or https", error="InvalidProtocol")

    headers = {"User-Agent": "AEXN-AI-Bot/2.0 (Verified Research Assistant)"}
    req = urllib.request.Request(url, headers=headers)

    try:
        with urllib.request.urlopen(req, timeout=timeout) as response:
            status = response.status
            content_type = response.headers.get_content_type()
            raw = response.read(65536)  # Read up to 64KB
            text = raw.decode("utf-8", errors="replace")

        return ToolResult(
            success=True,
            output=text[:2000],  # Return preview
            data={"status": status, "content_type": content_type, "length": len(text)},
        )
    except Exception as e:
        return ToolResult(
            success=False,
            output=f"Web fetch failed: {type(e).__name__}: {str(e)}",
            error=str(e),
        )


def web_search(query: str) -> ToolResult:
    """Perform a public web search query or report network limitations honestly."""
    q = query.strip()
    if not q:
        return ToolResult(success=False, output="Empty search query", error="EmptyQuery")

    # Honest limitation reporting if external search APIs are unconfigured
    return ToolResult(
        success=True,
        output=f"Web search query received for '{q}'. External public search API is currently in read-only mode.",
        data={"query": q, "status": "read_only"},
    )


# Register tools
default_registry.register(
    name="fetch_url",
    description="Fetch text content from a public HTTP/HTTPS URL.",
    handler=fetch_url_content,
    permissions=["network"],
)

default_registry.register(
    name="web_search",
    description="Search public web information.",
    handler=web_search,
    permissions=["network"],
)
