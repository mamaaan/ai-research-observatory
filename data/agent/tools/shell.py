"""Subprocess helpers."""
import subprocess


def run(cmd: list[str] | str, timeout: float = 60.0,
        cwd: str | None = None) -> tuple[int, str, str]:
    """Run a command, return (rc, stdout, stderr). Never raises on non-zero exit."""
    shell = isinstance(cmd, str)
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout,
            shell=shell,
            cwd=cwd,
        )
        return proc.returncode, proc.stdout, proc.stderr
    except subprocess.TimeoutExpired as e:
        return 124, e.stdout or "", e.stderr or "timeout"
