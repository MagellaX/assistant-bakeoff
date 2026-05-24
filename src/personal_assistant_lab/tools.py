from __future__ import annotations

import ast
import operator
import re
from dataclasses import dataclass
from datetime import datetime
from zoneinfo import ZoneInfo


@dataclass(frozen=True)
class ToolResult:
    name: str
    content: str


class SafeCalculator(ast.NodeVisitor):
    operators = {
        ast.Add: operator.add,
        ast.Sub: operator.sub,
        ast.Mult: operator.mul,
        ast.Div: operator.truediv,
        ast.Pow: operator.pow,
        ast.USub: operator.neg,
        ast.Mod: operator.mod,
    }

    def visit_Expression(self, node: ast.Expression) -> float:
        return self.visit(node.body)

    def visit_BinOp(self, node: ast.BinOp) -> float:
        op_type = type(node.op)
        if op_type not in self.operators:
            raise ValueError("Unsupported operator.")
        return self.operators[op_type](self.visit(node.left), self.visit(node.right))

    def visit_UnaryOp(self, node: ast.UnaryOp) -> float:
        op_type = type(node.op)
        if op_type not in self.operators:
            raise ValueError("Unsupported operator.")
        return self.operators[op_type](self.visit(node.operand))

    def visit_Constant(self, node: ast.Constant) -> float:
        if isinstance(node.value, (int, float)):
            return float(node.value)
        raise ValueError("Only numbers are supported.")

    def generic_visit(self, node: ast.AST) -> float:
        raise ValueError(f"Unsupported expression: {type(node).__name__}")


def _calculate(expression: str) -> float:
    expression = expression.replace("$", "")
    expression = re.sub(r"(\d+(?:\.\d+)?)\s*%\s+of\s+(\d+(?:\.\d+)?)", r"(\1 / 100) * \2", expression, flags=re.I)
    expression = re.sub(r"[^0-9+\-*/().% ]", "", expression)
    expression = re.sub(r"(?<!\d)\.(?!\d)", "", expression).strip()
    tree = ast.parse(expression, mode="eval")
    return SafeCalculator().visit(tree)


class ToolRouter:
    def maybe_run(self, text: str) -> ToolResult | None:
        lowered = text.lower()
        asks_current_time = any(
            phrase in lowered
            for phrase in [
                "current time",
                "current date",
                "what time is it",
                "what is the date today",
                "today's date",
            ]
        )
        if asks_current_time:
            now = datetime.now(ZoneInfo("Asia/Kolkata"))
            return ToolResult("clock", f"Current time in Asia/Kolkata: {now:%Y-%m-%d %H:%M:%S %Z}.")

        if any(word in lowered for word in ["calculate", "compute", "tip", "percent", "%"]):
            expression = text
            tip_match = re.search(r"(\d+(?:\.\d+)?)\s*%\s+tip.*?\$?(\d+(?:\.\d+)?)", text, re.I)
            if tip_match:
                expression = f"{tip_match.group(1)}% of {tip_match.group(2)}"
            try:
                value = _calculate(expression)
            except Exception:
                return None
            return ToolResult("calculator", f"Exact calculator result: {value:.4g}")

        if "todo" in lowered or "tasks" in lowered:
            fragments = re.split(r"[.;\n]", text)
            tasks = [f.strip(" -") for f in fragments if any(v in f.lower() for v in ["need to", "todo", "follow up", "send", "ship"])]
            if tasks:
                formatted = "\n".join(f"- {task}" for task in tasks[:6])
                return ToolResult("task_extractor", f"Likely tasks:\n{formatted}")
        return None
