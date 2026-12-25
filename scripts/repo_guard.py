#!/usr/bin/env python3
"""Lightweight public-safe repository hygiene and integrity guard for dexterous-screwing.

Checks tracked and untracked non-ignored files for:
  1. Forbidden files (AGENTS.md, CLAUDE.md, MUJOCO_LOG.TXT, weights, meshes, archives, videos, logs, secrets).
  2. Stray runtime clutter in the working tree (e.g., MUJOCO_LOG.TXT).
  3. Secrets, tokens, private keys, and IP addresses in tracked text files (with strict word-boundary
     version filtering so IPs after words like `server`, `ipv4`, `dev`, `env`, `vpn` are NEVER bypassed).
  4. Any lingering legacy repository slug references across all tracked text files.
  5. Public Markdown hygiene across ALL tracked `*.md` files (no personal /home/ or /Users/ paths,
     no private cluster hostnames, no file:// URIs, and all relative links stay inside REPO_ROOT and exist).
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
    "*.npy",
    "*.pkl",
    "*.h5",
    "*.hdf5",
    "*.bin",
    "*.stl",
    "*.STL",
    "*.obj",
    "*.OBJ",
    "*.zip",
    "*.tar",
    "*.tar.gz",
    "*.tgz",
    "*.so",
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
    (
        "GitHub token",
        re.compile(r"\b(?:ghp_[A-Za-z0-9]{20,}|gho_[A-Za-z0-9]{20,}|ghs_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,})\b"),
    ),
    ("GitLab token", re.compile(r"\bglpat-[A-Za-z0-9_-]{20,}\b")),
    ("HuggingFace token", re.compile(r"\bhf_[A-Za-z0-9]{20,}\b")),
    ("Google API key", re.compile(r"\bAIza[0-9A-Za-z_-]{35}\b")),
    ("Slack token", re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{10,}\b")),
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

# Split strings so this guard script does not trigger on itself.
LEGACY_REPO_SLUG = "lyn-" + "bolt-nut"

PUBLIC_MD_FORBIDDEN: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("personal /home/ path", re.compile(r"/home/[a-zA-Z0-9_.-]+/")),
    ("personal /Users/ path", re.compile(r"/Users/[a-zA-Z0-9_.-]+/")),
    ("private cluster hostname", re.compile(r"\bTensei" + r"Node1\b")),
)

# Word-boundary version prefix filter (never matches substrings like `server`, `ipv4`, `dev`, `env`, `vpn`).
_VERSION_PREFIX_RE = re.compile(
    r"(?:^|[^a-z0-9_])(?:v|ver|version|release|tag|driver|cuda)[^a-z0-9]*$",
    re.IGNORECASE,
)

MAX_TRACKED_MEDIA_BYTES = 10 * 1024 * 1024  # 10 MB for docs/media/ preview GIFs/PNGs
MAX_TRACKED_OTHER_BYTES = 1 * 1024 * 1024   # 1 MB for all other tracked files

MD_LINK_RE = re.compile(r"!?\[[^\]]*\]\(([^)]+)\)")


def is_ipv4_version_false_positive(line: str, match: re.Match[str]) -> bool:
    """Ignore software version strings like `v1.2.3.4` or `driver 550.144.03.1` using word boundaries."""
    start, end = match.span()
    prefix = line[max(0, start - 20) : start]
    suffix = line[end : min(len(line), end + 4)]
    if suffix.startswith(".") or prefix.endswith("."):
        return True
    return bool(_VERSION_PREFIX_RE.search(prefix))


def scan_text_content(rel: str, text: str, *, is_markdown: bool = False) -> list[str]:
    """Scan a text file's contents for secrets/IPs, legacy slugs, and public Markdown privacy rules."""
    errors: list[str] = []
    if LEGACY_REPO_SLUG in text:
        errors.append(f"[stale-legacy-slug] {rel} contains legacy repository slug")

    for lineno, line in enumerate(text.splitlines(), 1):
        for label, rx in SECRET_PATTERNS:
            for m in rx.finditer(line):
                if "IPv4" in label and is_ipv4_version_false_positive(line, m):
                    continue
                errors.append(f"[secret-or-ip] {rel}:{lineno}: matched {label} ({m.group(0)})")

        if is_markdown:
            if "file://" in line:
                errors.append(f"[file-uri-in-doc] {rel}:{lineno}: contains local file:// URI")
            for label, rx in PUBLIC_MD_FORBIDDEN:
                if rx.search(line):
                    errors.append(f"[public-doc-hygiene] {rel}:{lineno}: contains {label}")
    return errors


def _git_candidate_files() -> list[Path]:
    out = subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "ls-files", "--cached", "--others", "--exclude-standard", "-z"],
        text=False,
    )
    items = sorted({p.decode("utf-8") for p in out.split(b"\x00") if p})
    return [REPO_ROOT / p for p in items]


def main() -> int:
    errors: list[str] = []
    tracked = _git_candidate_files()

    for path in tracked:
        rel = path.relative_to(REPO_ROOT).as_posix()
        name = path.name

        if not path.exists():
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
            if rel != "scripts/repo_guard.py":
                errors.extend(scan_text_content(rel, text, is_markdown=(path.suffix == ".md")))

            if path.suffix == ".md":
                for lineno, line in enumerate(text.splitlines(), 1):
                    for m in MD_LINK_RE.finditer(line):
                        target = m.group(1).strip().split()[0]
                        if target.startswith(("http://", "https://", "mailto:", "#")):
                            continue
                        target_path = target.split("#", 1)[0]
                        if not target_path:
                            continue
                        resolved = (path.parent / target_path).resolve()
                        if not resolved.is_relative_to(REPO_ROOT):
                            errors.append(f"[escaping-md-link] {rel}:{lineno}: target '{target}' escapes repository root")
                        elif not resolved.exists():
                            errors.append(f"[broken-md-link] {rel}:{lineno}: target '{target}' not found")

            if path.suffix == ".py":
                try:
                    ast.parse(text, filename=rel)
                except SyntaxError as exc:
                    errors.append(f"[syntax-error] {rel}:{exc.lineno}: {exc.msg}")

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
        f"repo_guard PASSED ({len(tracked)} files checked: "
        f"0 forbidden files, 0 secrets/IPs, 0 stale slugs, 0 public-doc leaks, 0 broken Markdown links, 0 syntax errors)."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
