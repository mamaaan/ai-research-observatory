"""Read agent tools (Python files) and apply edits with versioning."""
from __future__ import annotations

import ast
import hashlib
from dataclasses import dataclass
from pathlib import Path

from observatory.agents.paths import tools_dir


@dataclass
class Tool:
    name: str
    path: Path
    content: str

    @property
    def hash(self) -> str:
        return hashlib.sha256(self.content.encode()).hexdigest()[:16]


def load_tools() -> list[Tool]:
    out = []
    for p in sorted(tools_dir().glob("*.py")):
        out.append(Tool(name=p.stem, path=p, content=p.read_text()))
    return out


def render_tools_index() -> str:
    """Short index for the agent's system prompt."""
    lines = ["Available tools (importable from data/agent/tools/):"]
    for t in load_tools():
        # parse top-level function signatures
        try:
            tree = ast.parse(t.content)
            for node in ast.walk(tree):
                if isinstance(node, ast.FunctionDef) and not node.name.startswith("_"):
                    args = ", ".join(a.arg for a in node.args.args)
                    lines.append(f"- {t.name}.{node.name}({args})")
        except SyntaxError:
            lines.append(f"- {t.name} (parse error)")
    return "\n".join(lines)


def apply_tool_change(tool_name: str, new_content: str) -> Tool | None:
    """Overwrite a tool file. Validates syntax before writing."""
    try:
        ast.parse(new_content)
    except SyntaxError:
        return None
    p = tools_dir() / f"{tool_name}.py"
    p.write_text(new_content)
    return Tool(name=tool_name, path=p, content=new_content)


def hash_content(content: str) -> str:
    return hashlib.sha256(content.encode()).hexdigest()[:16]
