import runpy

guard = runpy.run_path("scripts/check_research_scope.py")
violations = guard["violations"]
SCOPE = guard["SCOPE"]
BASE = {"id": "P1-1", "allowedPaths": ["research.py"]}
BODY = ("Research scope: P1-1\nActual market evidence: PENDING local run\n"
        "Acceptance: compare real prices\nNon-goals: unrelated changes")


def test_scope_rejects_unrelated_changes_and_missing_evidence():
    assert not violations(BASE, BASE, {"research.py"}, BODY)
    assert violations(BASE, BASE, {"collector.py"}, BODY)
    assert violations(BASE, BASE, {"research.py"}, "")
    assert violations(BASE, BASE, {"AGENTS.md"}, BODY)
    assert violations(BASE, BASE, {".github/workflows/ci.yml"}, BODY)


def test_scope_transition_requires_separate_authorized_governance_pr():
    head = {"id": "P1-2", "allowedPaths": ["next.py"]}
    approved = BODY + "\nUser approval reference: reviewed P1-1 report"
    assert violations(BASE, head, {SCOPE}, BODY)
    assert violations(BASE, head, {SCOPE, "next.py"}, approved)
    assert not violations(BASE, head, {SCOPE}, approved)
