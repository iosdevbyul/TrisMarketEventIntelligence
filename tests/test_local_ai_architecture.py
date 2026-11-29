"""Prevent direct local generation endpoints from returning to production code."""
import ast
from pathlib import Path


def test_no_direct_ollama_generation_endpoint():
    root = Path(__file__).resolve().parents[1]
    violations = []
    for path in (root / "src").rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if (isinstance(node, ast.Constant) and isinstance(node.value, str)
                    and any(endpoint in node.value for endpoint in ("/api/chat", "/api/generate"))):
                violations.append(f"{path.relative_to(root)}:{node.lineno}")
            if (isinstance(node, ast.Import)
                    and any(alias.name.split(".")[0] == "ollama" for alias in node.names)):
                violations.append(f"{path.relative_to(root)}:{node.lineno}")
            if isinstance(node, ast.ImportFrom) and (node.module or "").split(".")[0] == "ollama":
                violations.append(f"{path.relative_to(root)}:{node.lineno}")
    assert not violations, "Direct local inference references: " + ", ".join(violations)


def test_no_local_generation_in_shell_scripts():
    root = Path(__file__).resolve().parents[1]
    violations = [
        str(path.relative_to(root)) for path in (root / "scripts").rglob("*.sh")
        if any(endpoint in path.read_text(encoding="utf-8")
               for endpoint in ("/api/chat", "/api/generate", "ollama run "))
    ]
    assert not violations, violations
