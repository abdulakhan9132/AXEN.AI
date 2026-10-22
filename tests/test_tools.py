"""
tests/test_tools.py
===================
Tests for Calculator, ToolRegistry, Coding Tool, Image Adapter, and Agent Controller.
"""

from pathlib import Path
import pytest
from axen.tools.registry import ToolRegistry, ToolResult
from axen.tools.calculator import calculate
from axen.tools.coding import inspect_file, list_project_files
from axen.image.adapter import image_adapter
from axen.agent.controller import AgentController
from axen.agent.self_improvement import SelfImprovementManager, SecurityPolicyError


def test_calculator_safe_eval():
    """Verify accurate arithmetic computation via safe AST parsing."""
    res1 = calculate("2 + 3")
    assert res1.success is True
    assert res1.data["result"] == 5

    res2 = calculate("15 * 4")
    assert res2.success is True
    assert res2.data["result"] == 60

    res3 = calculate("sqrt(144) + 10")
    assert res3.success is True
    assert res3.data["result"] == 22

    # Division by zero
    res_div0 = calculate("10 / 0")
    assert res_div0.success is False
    assert "zero" in res_div0.output.lower()


def test_calculator_security_rejections():
    """Verify calculator strictly rejects unsafe code and malicious calls."""
    res_import = calculate("__import__('os').system('dir')")
    assert res_import.success is False

    res_open = calculate("open('secret.txt').read()")
    assert res_open.success is False


def test_tool_registry():
    """Verify registry registers and executes tools."""
    reg = ToolRegistry()
    reg.register(
        name="echo",
        description="Echo input",
        handler=lambda msg: ToolResult(success=True, output=msg),
    )
    result = reg.execute("echo", msg="hello aexn")
    assert result.success is True
    assert result.output == "hello aexn"

    # Missing tool
    result_missing = reg.execute("non_existent")
    assert result_missing.success is False


def test_coding_tools():
    """Verify coding inspection tool functions within workspace and denies outside paths."""
    res = list_project_files(".")
    assert res.success is True
    assert res.data["count"] > 0

    # Test file inspection
    res_file = inspect_file("README.md", max_lines=10)
    assert res_file.success is True

    # Traversal attack check
    res_escape = inspect_file("../../Windows/System32/drivers/etc/hosts")
    assert res_escape.success is False
    assert "outside" in res_escape.output.lower() or "denied" in res_escape.output.lower()


def test_image_adapter():
    """Verify image adapter is connected."""
    assert image_adapter is not None
    # Check if is_available returns boolean
    avail = image_adapter.is_available()
    assert isinstance(avail, bool)


def test_agent_controller_cycle(tmp_path):
    """Verify PLAN -> INSPECT -> PROPOSE -> STAGE -> VERIFY -> REPORT workflow."""
    controller = AgentController(workspace_root=tmp_path)

    plan = controller.plan("Improve helper docstring")
    assert plan["stage"] == "PLAN"

    prop = controller.propose("test_file.py", "x = 42\n", "Add constant")
    assert prop.checksum != ""

    staged_path = controller.stage(prop)
    assert staged_path.exists()

    verified = controller.verify(prop, staged_path)
    assert verified is True

    report = controller.report(prop)
    assert report["action_required"] == "Human Approval Required to Deploy (Autonomy Level 2)"


def test_self_improvement_human_authorization(tmp_path):
    """Verify that candidate changes cannot be applied without human approval signature."""
    manager = SelfImprovementManager(workspace_root=tmp_path, approval_secret="super-secret")
    assert manager.check_autonomy_level() == 2

    staged = tmp_path / "staged.py"
    staged.write_text("x = 10")
    target = tmp_path / "target.py"

    # Attempt without signature must raise SecurityPolicyError
    with pytest.raises(SecurityPolicyError):
        manager.apply_staged_change(staged, target, human_approval_signature=None)
