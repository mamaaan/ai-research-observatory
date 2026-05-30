"""Single source of truth for filesystem layout of agent data."""
from pathlib import Path


def project_root() -> Path:
    """Two levels up from src/observatory/agents/ -> project root."""
    return Path(__file__).resolve().parent.parent.parent.parent


def agent_data_dir() -> Path:
    return project_root() / "data" / "agent"


def skills_dir() -> Path:
    return agent_data_dir() / "skills"


def tools_dir() -> Path:
    return agent_data_dir() / "tools"


def benchmarks_dir() -> Path:
    return agent_data_dir() / "benchmarks"


def model_routing_path() -> Path:
    return agent_data_dir() / "model_routing.yaml"
