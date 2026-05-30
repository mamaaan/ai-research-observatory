"""Read skill markdown files; propose & apply bounded edits with versioning."""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from observatory.agents.paths import skills_dir


@dataclass
class Skill:
    name: str
    path: Path
    content: str

    @property
    def hash(self) -> str:
        return hashlib.sha256(self.content.encode()).hexdigest()[:16]


def load_skills() -> list[Skill]:
    out = []
    for p in sorted(skills_dir().glob("*.md")):
        out.append(Skill(name=p.stem, path=p, content=p.read_text()))
    return out


def render_skills_as_system_prompt() -> str:
    """Concatenate all skills into a single system message."""
    sections = []
    for s in load_skills():
        sections.append(f"## {s.name}\n{s.content}")
    return (
        "You are a local coding agent following these skills:\n\n"
        + "\n\n".join(sections)
        + "\n\nFollow these patterns when generating code."
    )


def apply_skill_edit(skill_name: str, new_content: str) -> Skill:
    """Overwrite a skill file (creates if missing)."""
    p = skills_dir() / f"{skill_name}.md"
    p.write_text(new_content)
    return Skill(name=skill_name, path=p, content=new_content)


def restore_skill(skill_name: str, content: str) -> None:
    """Rollback a skill to a previous content."""
    p = skills_dir() / f"{skill_name}.md"
    p.write_text(content)


def hash_content(content: str) -> str:
    return hashlib.sha256(content.encode()).hexdigest()[:16]
