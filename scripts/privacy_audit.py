from __future__ import annotations

import argparse
import re
import subprocess
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MAX_FILE_BYTES = 1_000_000

FORBIDDEN_PARTS = {
    ".venv",
    ".runtime",
    ".bootstrap",
    ".cache",
    "__pycache__",
    "artifacts",
    "data",
    "datasets",
    "models",
    "private",
    "runs",
    "wandb",
    "lightning_logs",
}
FORBIDDEN_SUFFIXES = {
    ".7z", ".bin", ".bmp", ".ckpt", ".csv", ".gif", ".jpeg", ".jpg",
    ".npy", ".npz", ".parquet", ".pem", ".png", ".pt", ".pth", ".rar",
    ".safetensors", ".tar", ".tsv", ".webp", ".zip",
}
FORBIDDEN_EXACT_NAMES = {".env", "id_rsa", "id_ed25519"}
TEXT_SUFFIXES = {
    "", ".gitignore", ".ini", ".json", ".md", ".py", ".sh", ".toml",
    ".txt", ".yaml", ".yml",
}
CONTENT_PATTERNS = {
    "private key": re.compile(r"BEGIN (?:RSA |OPENSSH |EC )?PRIVATE KEY"),
    "GitHub token": re.compile(r"(?:github_pat_|ghp_)[A-Za-z0-9_]+"),
    "AWS access key": re.compile(r"AKIA[0-9A-Z]{16}"),
    "hardcoded Windows competition path": re.compile(r"[A-Za-z]:[\\\\/]AIC-mdltrain", re.I),
    "macOS user path": re.compile(r"/Users/[^/\\s]+/"),
    "remote access detail": re.compile(r"(?:tailscale|magicdns|ssh\s+[^<\\s]+@)", re.I),
}


def git_staged_files() -> list[Path]:
    result = subprocess.run(
        ["git", "diff", "--cached", "--name-only", "--diff-filter=ACMR", "-z"],
        cwd=PROJECT_ROOT,
        check=True,
        capture_output=True,
    )
    return [PROJECT_ROOT / item.decode() for item in result.stdout.split(b"\0") if item]


def tree_files() -> list[Path]:
    return [
        path
        for path in PROJECT_ROOT.rglob("*")
        if path.is_file() and ".git" not in path.relative_to(PROJECT_ROOT).parts
    ]


def audit(paths: list[Path]) -> list[str]:
    errors: list[str] = []
    for path in paths:
        relative = path.relative_to(PROJECT_ROOT)
        lower_parts = {part.lower() for part in relative.parts}
        if lower_parts & FORBIDDEN_PARTS:
            errors.append(f"forbidden directory: {relative}")
        if path.name.lower() in FORBIDDEN_EXACT_NAMES:
            errors.append(f"forbidden filename: {relative}")
        if path.suffix.lower() in FORBIDDEN_SUFFIXES:
            errors.append(f"forbidden file type: {relative}")
        if path.exists() and path.stat().st_size > MAX_FILE_BYTES:
            errors.append(f"file exceeds {MAX_FILE_BYTES} bytes: {relative}")
        if path.suffix.lower() not in TEXT_SUFFIXES or not path.exists():
            continue
        if path.resolve() == Path(__file__).resolve():
            # This source intentionally contains the signatures it detects.
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            errors.append(f"non-UTF-8 text file: {relative}")
            continue
        for label, pattern in CONTENT_PATTERNS.items():
            if pattern.search(text):
                errors.append(f"{label}: {relative}")
    return errors


def main() -> None:
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--tree", action="store_true", help="Audit the worktree")
    mode.add_argument("--staged", action="store_true", help="Audit staged files")
    args = parser.parse_args()

    paths = tree_files() if args.tree else git_staged_files()
    errors = sorted(set(audit(paths)))
    if errors:
        print("privacy_audit_failed")
        for error in errors:
            print(f"- {error}")
        raise SystemExit(1)
    print(f"privacy_audit_ok files={len(paths)} mode={'tree' if args.tree else 'staged'}")


if __name__ == "__main__":
    main()
