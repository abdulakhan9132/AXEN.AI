"""
axen/tools/calculator.py
========================
Safe AST-based arithmetic calculator for AEXN AI.

Security:
- Never uses unrestricted eval() or exec().
- Strictly evaluates a whitelisted AST subset of binary, unary, and mathematical operations.
"""

import ast
import math
import operator
import re
from typing import Union, Any
from axen.tools.registry import ToolResult, default_registry

SAFE_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}

SAFE_FUNCTIONS = {
    "sqrt": math.sqrt,
    "abs": abs,
    "round": round,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "log": math.log,
    "log10": math.log10,
    "exp": math.exp,
    "ceil": math.ceil,
    "floor": math.floor,
}

SAFE_CONSTANTS = {
    "pi": math.pi,
    "e": math.e,
}


def _eval_ast(node: ast.AST) -> Union[int, float]:
    """Recursively evaluate an AST node safely."""
    if isinstance(node, ast.Expression):
        return _eval_ast(node.body)

    if isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float)):
            return node.value
        raise ValueError(f"Unsupported constant type: {type(node.value).__name__}")

    if isinstance(node, ast.BinOp):
        op_type = type(node.op)
        if op_type not in SAFE_OPERATORS:
            raise ValueError(f"Unsupported binary operator: {op_type.__name__}")
        left = _eval_ast(node.left)
        right = _eval_ast(node.right)
        if op_type in (ast.Div, ast.FloorDiv, ast.Mod) and right == 0:
            raise ZeroDivisionError("Division by zero is undefined")
        if op_type == ast.Pow and (abs(right) > 100 or abs(left) > 1e6):
            raise ValueError("Exponentiation values exceed safety thresholds")
        return SAFE_OPERATORS[op_type](left, right)

    if isinstance(node, ast.UnaryOp):
        op_type = type(node.op)
        if op_type not in SAFE_OPERATORS:
            raise ValueError(f"Unsupported unary operator: {op_type.__name__}")
        operand = _eval_ast(node.operand)
        return SAFE_OPERATORS[op_type](operand)

    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name):
            raise ValueError("Only direct safe mathematical functions are allowed")
        func_name = node.func.id
        if func_name not in SAFE_FUNCTIONS:
            raise ValueError(f"Function '{func_name}' is not in the safe mathematical whitelist")
        args = [_eval_ast(arg) for arg in node.args]
        return SAFE_FUNCTIONS[func_name](*args)

    if isinstance(node, ast.Name):
        if node.id in SAFE_CONSTANTS:
            return SAFE_CONSTANTS[node.id]
        raise ValueError(f"Variable '{node.id}' is undefined")

    raise ValueError(f"Disallowed AST element: {type(node).__name__}")


def extract_math_expression(query: str) -> str:
    """Extract arithmetic expression from common natural language query formulations."""
    q = query.strip()
    # Patterns like "What is 2 + 3?", "Calculate 5 * 10", "2 + 3 = ?"
    m = re.search(r"(?:what\s+is|calculate|evaluate|solve)?\s*([0-9\.\+\-\*\/\^\(\)\%\s_a-z]+)\??$", q, re.IGNORECASE)
    if m:
        candidate = m.group(1).strip()
        # Clean trailing equals, question marks
        candidate = candidate.rstrip("?=").strip()
        # Check if contains at least one digit
        if any(c.isdigit() for c in candidate):
            # Replace common word operators
            candidate = re.sub(r"\bplus\b", "+", candidate, flags=re.IGNORECASE)
            candidate = re.sub(r"\bminus\b", "-", candidate, flags=re.IGNORECASE)
            candidate = re.sub(r"\btimes\b|\bmultiplied\s+by\b", "*", candidate, flags=re.IGNORECASE)
            candidate = re.sub(r"\bdivided\s+by\b", "/", candidate, flags=re.IGNORECASE)
            return candidate
    return q


def calculate(expression: str) -> ToolResult:
    """
    Safely evaluate an arithmetic expression using AST parsing.
    """
    clean_expr = extract_math_expression(expression)
    if not clean_expr:
        return ToolResult(success=False, output="Empty mathematical expression provided.", error="EmptyExpression")

    try:
        parsed = ast.parse(clean_expr, mode="eval")
        result = _eval_ast(parsed)
        # Format clean integer if exact
        if isinstance(result, float) and result.is_integer():
            formatted = str(int(result))
        else:
            formatted = f"{result:.6g}" if isinstance(result, float) else str(result)

        return ToolResult(
            success=True,
            output=f"{clean_expr} = {formatted}",
            data={"expression": clean_expr, "result": result, "formatted": formatted},
        )
    except ZeroDivisionError:
        return ToolResult(success=False, output="Error: Division by zero", error="ZeroDivisionError")
    except Exception as e:
        return ToolResult(success=False, output=f"Calculation error: {str(e)}", error=str(e))


# Register tool
default_registry.register(
    name="calculator",
    description="Safely evaluate arithmetic and mathematical expressions using AST parsing.",
    handler=calculate,
    permissions=[],
)
