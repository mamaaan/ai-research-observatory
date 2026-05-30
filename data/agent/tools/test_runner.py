"""Run a single Python file's assertions / pytest collection."""
import sys
import subprocess
from pathlib import Path


def run_pytest(file_path: str | Path, timeout: float = 30.0) -> dict:
    """Run pytest on a file. Returns {passed, failed, exit_code, output}."""
    p = Path(file_path)
    if not p.exists():
        return {"passed": 0, "failed": 0, "exit_code": -1, "output": f"missing: {p}"}

    cmd = [sys.executable, "-m", "pytest", str(p), "-q", "--no-header", "-x"]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired as e:
        return {"passed": 0, "failed": 1, "exit_code": 124, "output": str(e)}

    output = proc.stdout + proc.stderr
    passed = output.count(" passed")
    failed = output.count(" failed") + output.count(" error")
    return {
        "passed": passed,
        "failed": failed,
        "exit_code": proc.returncode,
        "output": output[-500:],
    }


def run_assertions(file_path: str | Path, timeout: float = 30.0) -> dict:
    """Execute a Python file directly. Pass iff exit_code == 0."""
    p = Path(file_path)
    if not p.exists():
        return {"success": False, "exit_code": -1, "output": f"missing: {p}"}
    try:
        proc = subprocess.run(
            [sys.executable, str(p)],
            capture_output=True, text=True, timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        return {"success": False, "exit_code": 124, "output": "timeout"}
    output = proc.stdout + proc.stderr
    return {"success": proc.returncode == 0, "exit_code": proc.returncode, "output": output[-500:]}
