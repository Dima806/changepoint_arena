"""House and project convention checks (mechanical, not prose).

Enforced here, so CLAUDE.md states a rule once and CI proves it:

- NO EM DASHES anywhere in the code or docs we own.
- UV ONLY: dependency installs go through uv, never through pip, conda or poetry.
- NOTEBOOKS 01-06: every notebook is named 0[1-6]_*.ipynb, nothing else.
- DELAY-AND-FALSE-ALARM-MEASURED: the arena reports BOTH detection delay and the
  false-alarm rate. A "did it detect the change" pass/fail alone is rejected.
- FROM SCRATCH: no detector imports ruptures (it is a validation reference only).

Exit code is non-zero if anything is found, so ``make conventions`` fails CI.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EXCLUDE_DIRS = {
    ".git",
    ".venv",
    "outputs",
    "__pycache__",
    ".ruff_cache",
    ".pytest_cache",
    ".mypy_cache",
    ".llm",
    "node_modules",
    ".ipynb_checkpoints",
}
TEXT_EXT = {".py", ".md", ".toml", ".yaml", ".yml", ".cfg", ".ini", ".txt"}
EM_DASH = "\u2014"
PIP_PATTERNS = [
    re.compile(r"\bpip[0-9]* install\b"),
    re.compile(r"\bpython -m pip\b"),
    re.compile(r"\bconda (install|create|env)\b"),
    re.compile(r"\bpoetry (add|install)\b"),
]


def _owned_files() -> list[Path]:
    files: list[Path] = []
    for path in ROOT.rglob("*"):
        if any(part in EXCLUDE_DIRS for part in path.parts):
            continue
        if path.is_file():
            files.append(path)
    return files


def _read(path: Path) -> str | None:
    try:
        return path.read_text(encoding="utf-8")
    except (UnicodeDecodeError, OSError):
        return None


def _is_scanned_text(path: Path) -> bool:
    return path.suffix in TEXT_EXT or path.name == "Makefile"


def check_em_dashes(files: list[Path]) -> list[str]:
    findings: list[str] = []
    for path in files:
        if not (_is_scanned_text(path) or path.suffix == ".ipynb"):
            continue
        text = _read(path)
        if text is None or EM_DASH not in text:
            continue
        for lineno, line in enumerate(text.splitlines(), start=1):
            if EM_DASH in line:
                rel = path.relative_to(ROOT)
                findings.append(f"em dash: {rel}:{lineno}")
    return findings


def check_uv_only(files: list[Path]) -> list[str]:
    findings: list[str] = []
    for path in files:
        if not _is_scanned_text(path):
            continue
        text = _read(path)
        if text is None:
            continue
        for lineno, line in enumerate(text.splitlines(), start=1):
            for pattern in PIP_PATTERNS:
                if pattern.search(line):
                    rel = path.relative_to(ROOT)
                    findings.append(f"non-uv install: {rel}:{lineno}: {line.strip()}")
    return findings


def check_notebook_names() -> list[str]:
    pattern = re.compile(r"^0[1-6]_.+\.ipynb$")
    findings: list[str] = []
    nb_dir = ROOT / "notebooks"
    if not nb_dir.is_dir():
        return findings
    for nb in sorted(nb_dir.glob("*.ipynb")):
        if not pattern.match(nb.name):
            findings.append(f"notebook name off 01-06: notebooks/{nb.name}")
    return findings


def check_delay_and_false_alarm() -> list[str]:
    arena = ROOT / "src" / "evaluation" / "comparison.py"
    text = _read(arena)
    if text is None:
        return [f"arena missing: {arena.relative_to(ROOT)}"]
    findings: list[str] = []
    if "delay" not in text:
        findings.append("arena does not report detection delay")
    if "false_alarm" not in text:
        findings.append("arena does not report false-alarm rate")
    return findings


def check_from_scratch() -> list[str]:
    findings: list[str] = []
    detectors = ROOT / "src" / "detectors"
    for path in sorted(detectors.glob("*.py")):
        text = _read(path)
        if text is None:
            continue
        if "import ruptures" in text or "from ruptures" in text:
            findings.append(f"detector imports ruptures: src/detectors/{path.name}")
    return findings


def main() -> int:
    files = _owned_files()
    findings = (
        check_em_dashes(files)
        + check_uv_only(files)
        + check_notebook_names()
        + check_delay_and_false_alarm()
        + check_from_scratch()
    )
    if findings:
        print(f"check_conventions: {len(findings)} finding(s)")
        for finding in findings:
            print(f"  - {finding}")
        return 1
    print("check_conventions: zero findings")
    return 0


if __name__ == "__main__":
    sys.exit(main())
