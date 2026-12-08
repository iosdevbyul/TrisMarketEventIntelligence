"""Check the base branch's active research scope for a pull request."""
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

SCOPE = "config/active_research_scope.json"
GOVERNANCE = {SCOPE, "AGENTS.md", "scripts/check_research_scope.py",
              "tests/test_research_scope_guard.py", ".github/workflows/ci.yml"}


def violations(base: dict | None, head: dict, paths: set[str], body: str) -> list[str]:
    active = base if base is not None else head
    errors = []
    if f"Research scope: {active['id']}" not in body.splitlines():
        errors.append("PR must declare the active research scope")
    for field in ("Actual market evidence:", "Acceptance:", "Non-goals:"):
        if not any(line.startswith(field) and line[len(field):].strip()
                   for line in body.splitlines()):
            errors.append(f"Missing PR field: {field}")
    if base is not None and (base != head or paths & GOVERNANCE):
        if not paths <= GOVERNANCE:
            errors.append("Scope transitions must be governance-only PRs")
        if not any(line.startswith("User approval reference:") and line.split(":", 1)[1].strip()
                   for line in body.splitlines()):
            errors.append("Scope transition requires a user approval reference")
    else:
        outside = paths - set(active["allowedPaths"])
        if outside:
            errors.append("Out of scope: " + ", ".join(sorted(outside)))
    return errors


def git(*args: str) -> str:
    return subprocess.check_output(["git", *args], text=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", required=True)
    parser.add_argument("--head", required=True)
    parser.add_argument("--event", type=Path, required=True)
    args = parser.parse_args()
    base_files = set(git("ls-tree", "-r", "--name-only", args.base).splitlines())
    base = json.loads(git("show", f"{args.base}:{SCOPE}")) if SCOPE in base_files else None
    head = json.loads(git("show", f"{args.head}:{SCOPE}"))
    paths = set(git("diff", "--no-renames", "--name-only", "-z",
                    f"{args.base}...{args.head}").split("\0")) - {""}
    body = json.loads(args.event.read_text(encoding="utf-8"))["pull_request"]["body"] or ""
    errors = violations(base, head, paths, body)
    if errors:
        raise SystemExit("\n".join(errors))
    print(f"Research scope accepted: {head['id']}; {len(paths)} changed paths")


if __name__ == "__main__":
    main()
