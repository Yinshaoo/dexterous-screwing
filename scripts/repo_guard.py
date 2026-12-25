#!/usr/bin/env python3
"""Lightweight public-safe repository hygiene and integrity guard for dexterous-screwing.

Checks tracked files (via `git ls-files`) and the working tree for:
  1. Forbidden tracked files (AGENTS.md, CLAUDE.md, MUJOCO_LOG.TXT, weights, videos, logs, secrets).
  2. Stray runtime clutter in the working tree (e.g., MUJOCO_LOG.TXT).
  3. Secrets, tokens, private keys, and IP addresses in tracked text files.
  4. Hardcoded stale legacy repository code-root paths.
  5. Public-doc hygiene (no personal home paths, file:// URIs, or broken relative Markdown links).
  6. Large tracked binary bloat (preserving compact README preview media under docs/media/).
  7. Python syntax validity (AST parse) across all tracked .py files.

Run from the repository root:
    python3 scripts/repo_guard.py
"""

from __future__ import annotations

import ast
import fnmatch
import re
import subprocess
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]

FORBIDDEN_EXACT_NAMES = {
    "AGENTS.md",
    "CLAUDE.md",
    "MUJOCO_LOG.TXT",
    ".env",
}

FORBIDDEN_GLOBS = (
    ".env.*",
    "*.pem",
    "*.key",
    "*.p12",
    "*.pt",
    "*.pth",
    "*.onnx",
    "*.ckpt",
    "*.safetensors",
    "*.npz",
    "*.pkl",
    "*.zip",
    "*.tar.gz",
    "*.mp4",
    "*.avi",
    "*.mov",
    "*.log",
    "*.pyc",
    "*.pyo",
    "*.bak",
)

TEXT_SUFFIXES = {
    ".py",
    ".md",
    ".sbatch",
    ".sh",
    ".toml",
    ".json",
    ".yaml",
    ".yml",
    ".txt",
    ".cfg",
    ".ini",
    "",
}

SECRET_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("GitHub token", re.compile(r"\b(?:ghp_[A-Za-z0-9]{20,}|gho_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,})\b")),
    ("OpenAI/API key", re.compile(r"\bsk-[A-Za-z0-9]{20,}\b")),
    ("AWS access key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("Private key block", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----")),
    (
        "Private RFC1918 IP",
        re.compile(r"\b(?:10\.\d{1,3}\.\d{1,3}\.\d{1,3}|172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3}|192\.168\.\d{1,3}\.\d{1,3})\b"),
    ),
    (
        "Public non-loopback IPv4",
        re.compile(r"\b(?!0\.0\.0\.0\b)(?!127\.0\.0\.1\b)(?:[1-9]\d?|1\d\d|2[0-4]\d|25[0-5])\.(?:\d{1,3}\.){2}(?:\d{1,3})\b"),
    ),
)

# Split string so this guard script does not match itself.
LEGACY_REPO_SLUG = "lyn-" + "bolt-nut"
LEGACY_PATHS = (
    "/home/yinsh/code/" + LEGACY_REPO_SLUG,
    "/data/shared/yinsh/" + LEGACY_REPO_SLUG,
)

STRICT_PUBLIC_DOCS = {
    "README.md",
    "docs/repo-map.md",
    "docs/development-workflow.md",
    "scripts/repo_guard.py",
}

STRICT_PUBLIC_FORBIDDEN = (
    ("personal /home/ path", re.compile(r"/home/[a-zA-Z0-9_.-]+/")),
    ("personal /Users/ path", re.compile(r"/Users/[a-zA-Z0-9_.-]+/")),
    ("private cluster hostname", re.compile(r"\bTensei" + r"Node1\b")),
)

MAX_TRACKED_MEDIA_BYTES = 10 * 1024 * 1024  # 10 MB for docs/media/ preview GIFs/PNGs
MAX_TRACKED_OTHER_BYTES = 1 * 1024 * 1024   # 1 MB for all other tracked files

MD_LINK_RE = re.compile(r"!?\[[^\]]*\]\(([^)]+)\)")


def _git_tracked_files() -> list[Path]:
    out = subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "ls-files", "--cached", "--others", "--exclude-standard", "-z"],
        text=False,
    )
    items = sorted({p.decode("utf-8") for p in out.split(b"\x00") if p})
    return [REPO_ROOT / p for p in items]


def _is_ipv4_version_false_positive(line: str, match: re.Match[str]) -> bool:
    """Ignore software version strings like v1.2.3.4 or 1.0.0.x adjacent to version keywords."""
    start, end = match.span()
    prefix = line[max(0, start - 12) : start].lower()
    suffix = line[end : min(len(line), end + 4)].lower()
    if any(tok in prefix for tok in ("v", "ver", "version", "release", "tag", "driver", "cuda")):
        return True
    if suffix.startswith(".") or prefix.endswith("."):
        return True
    return False


def main() -> int:
    errors: list[str] = []
    tracked = _git_tracked_files()

    # 1. Check tracked files: forbidden names/globs, size caps, secrets, stale paths, syntax.
    for path in tracked:
        rel = path.relative_to(REPO_ROOT).as_posix()
        name = path.name

        if not path.exists():
            # Deleted in working tree (not yet committed)
            continue

        if name in FORBIDDEN_EXACT_NAMES or "__pycache__" in path.parts:
            errors.append(f"[forbidden-tracked] {rel}")
        elif any(fnmatch.fnmatch(name, pat) for pat in FORBIDDEN_GLOBS):
            errors.append(f"[forbidden-glob] {rel}")

        size = path.stat().st_size
        if rel.startswith("docs/media/"):
            if size > MAX_TRACKED_MEDIA_BYTES:
                errors.append(f"[oversize-media] {rel} ({size / (1024 * 1024):.2f} MB > 10 MB)")
        elif size > MAX_TRACKED_OTHER_BYTES:
            errors.append(f"[oversize-file] {rel} ({size / (1024 * 1024):.2f} MB > 1 MB)")

        if path.suffix in TEXT_SUFFIXES or name == ".gitignore":
            text = path.read_text(encoding="utf-8", errors="replace")

            for legacy in LEGACY_PATHS:
                if legacy in text:
                    errors.append(f"[stale-legacy-path] {rel} contains legacy path '{legacy}'")

            for lineno, line in enumerate(text.splitlines(), 1):
                for label, rx in SECRET_PATTERNS:
                    for m in rx.finditer(line):
                        if "IPv4" in label and _is_ipv4_version_false_positive(line, m):
                            continue
                        errors.append(f"[secret-or-ip] {rel}:{lineno}: matched {label} ({m.group(0)})")

                if rel in STRICT_PUBLIC_DOCS and rel != "scripts/repo_guard.py":
                    for label, rx in STRICT_PUBLIC_FORBIDDEN:
                        if rx.search(line):
                            errors.append(f"[public-doc-hygiene] {rel}:{lineno}: contains {label}")

            if path.suffix == ".md":
                for lineno, line in enumerate(text.splitlines(), 1):
                    if "file://" in line:
                        errors.append(f"[file-uri-in-doc] {rel}:{lineno}: contains local file:// URI")
                    for m in MD_LINK_RE.finditer(line):
                        target = m.group(1).strip().split()[0]
                        if target.startswith(("http://", "https://", "mailto:", "#")):
                            continue
                        target_path = target.split("#", 1)[0]
                        if not target_path:
                            continue
                        resolved = (path.parent / target_path).resolve()
                        if not resolved.exists():
                            errors.append(f"[broken-md-link] {rel}:{lineno}: target '{target}' not found")

            if path.suffix == ".py":
                try:
                    ast.parse(text, filename=rel)
                except SyntaxError as exc:
                    errors.append(f"[syntax-error] {rel}:{exc.lineno}: {exc.msg}")

    # 2. Check working tree for stray MUJOCO_LOG.TXT files.
    for stray in REPO_ROOT.rglob("MUJOCO_LOG.TXT"):
        if ".git" in stray.parts:
            continue
        errors.append(f"[stray-runtime-file] {stray.relative_to(REPO_ROOT).as_posix()} exists in working tree")

    if errors:
        print(f"repo_guard FAILED with {len(errors)} issue(s):", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 1

    print(
        f"repo_guard PASSED ({len(tracked)} tracked files checked: "
        f"0 forbidden files, 0 secrets/IPs, 0 stale paths, 0 broken Markdown links, 0 syntax errors)."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
