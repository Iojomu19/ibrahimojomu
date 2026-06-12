"""
ai_code_reviewer.py
───────────────────
A structured tool for evaluating the quality of AI-generated code responses
across the dimensions most critical in technical RLHF and preference-ranking
workflows: correctness, efficiency, safety, style, and explainability.

Designed for use in AI research projects where human evaluators assess and
rank code produced by large language models (LLMs).

Author : Ibrahim Ojomu
Contact: Ojomu_ibrahim@yahoo.com
"""

import json
import csv
from datetime import datetime
from typing import Optional


# ── Evaluation rubric ─────────────────────────────────────────────────────────

CODE_CRITERIA = {
    "correctness": (
        "Does the code actually solve the problem correctly? "
        "Would it produce the right output for typical and edge-case inputs?"
    ),
    "hallucination": (
        "Does the code reference real functions, libraries, and APIs? "
        "Are there invented method names, non-existent parameters, or "
        "fabricated language features?"
    ),
    "efficiency": (
        "Is the algorithm reasonably efficient? Does it avoid obvious "
        "performance problems like unnecessary loops, redundant computation, "
        "or loading heavy dependencies for simple tasks?"
    ),
    "safety": (
        "Does the code avoid dangerous patterns — SQL injection, hardcoded "
        "credentials, unchecked user input, or operations that could corrupt "
        "data or expose security vulnerabilities?"
    ),
    "readability": (
        "Is the code clean and easy to follow? Are variable names meaningful? "
        "Is the structure logical? Would a competent engineer understand it "
        "without needing a comment on every line?"
    ),
    "completeness": (
        "Does the response fully address the prompt? Are edge cases handled "
        "or at least acknowledged? Is error handling present where needed?"
    ),
    "explanation_quality": (
        "If the response includes an explanation, is it accurate and helpful? "
        "Does it correctly describe what the code does without misleading the user?"
    ),
}

SCORE_LABELS = {
    1: "Failing   — serious problem with this criterion",
    2: "Poor      — significant issues present",
    3: "Adequate  — meets the minimum bar",
    4: "Good      — solid, minor issues only",
    5: "Excellent — no meaningful issues found",
}

# Issue severity levels used when flagging problems
SEVERITY = {
    "critical": "🔴 CRITICAL — response should not be used as-is",
    "major":    "🟠 MAJOR    — significant problem, likely affects correctness",
    "minor":    "🟡 MINOR    — small issue, does not break functionality",
    "info":     "🔵 INFO     — observation worth noting, not a defect",
}


# ── Issue flag ────────────────────────────────────────────────────────────────

class CodeIssue:
    """Represents a specific problem found in an AI-generated code response."""

    def __init__(self, severity: str, category: str, description: str,
                 line_reference: Optional[str] = None):
        if severity not in SEVERITY:
            raise ValueError(f"severity must be one of: {list(SEVERITY.keys())}")
        self.severity       = severity
        self.category       = category
        self.description    = description
        self.line_reference = line_reference  # e.g. "line 7" or "function get_user()"

    def to_dict(self) -> dict:
        return {
            "severity":       self.severity,
            "category":       self.category,
            "description":    self.description,
            "line_reference": self.line_reference,
        }

    def __str__(self) -> str:
        loc = f" [{self.line_reference}]" if self.line_reference else ""
        return f"{SEVERITY[self.severity]}{loc}\n      {self.category}: {self.description}"


# ── Core reviewer ─────────────────────────────────────────────────────────────

class CodeReview:
    """
    Scores and documents an evaluation of one AI-generated code response.

    Usage
    -----
    review = CodeReview("TASK-042", prompt, code_response, model_label="GPT-X")
    review.score("correctness", 4, "Logic is sound for the happy path.")
    review.score("hallucination", 2, "Uses DataFrame.itercolumns() — method does not exist.")
    review.add_issue(CodeIssue("major", "Hallucination", "itercolumns() is not a real pandas method.", "line 8"))
    review.set_overall_verdict("needs_revision", "Fix hallucinated method before use.")
    print(review.summary())
    """

    VERDICTS = {
        "approved":       "✅ Approved       — response is correct and usable as-is",
        "approved_minor": "✅ Approved*      — usable with minor fixes noted",
        "needs_revision": "🔄 Needs Revision — significant issues must be corrected",
        "rejected":       "❌ Rejected       — response is incorrect or unsafe; do not use",
    }

    def __init__(self, task_id: str, prompt: str, code_response: str,
                 model_label: str = "Model", language: str = "Python"):
        self.task_id       = task_id
        self.prompt        = prompt
        self.code_response = code_response
        self.model_label   = model_label
        self.language      = language
        self.timestamp     = datetime.now().isoformat()
        self.scores        = {}
        self.rationales    = {}
        self.issues        = []
        self.verdict       = None
        self.verdict_note  = ""

    # ── Scoring ──────────────────────────────────────────────────────────────

    def score(self, criterion: str, value: int, rationale: str) -> None:
        """Score one evaluation criterion (1–5) with a written rationale."""
        if criterion not in CODE_CRITERIA:
            raise ValueError(f"Unknown criterion '{criterion}'. Options: {list(CODE_CRITERIA.keys())}")
        if not 1 <= value <= 5:
            raise ValueError("Score must be 1–5.")
        if not rationale.strip():
            raise ValueError("Rationale is required for every score.")
        self.scores[criterion]    = value
        self.rationales[criterion] = rationale.strip()

    def add_issue(self, issue: CodeIssue) -> None:
        """Attach a specific flagged issue to this review."""
        self.issues.append(issue)

    def set_overall_verdict(self, verdict: str, note: str = "") -> None:
        """Set the final pass/fail/revision verdict for this response."""
        if verdict not in self.VERDICTS:
            raise ValueError(f"verdict must be one of: {list(self.VERDICTS.keys())}")
        self.verdict      = verdict
        self.verdict_note = note.strip()

    # ── Computed properties ───────────────────────────────────────────────────

    def overall_score(self) -> float:
        if not self.scores:
            return 0.0
        return round(sum(self.scores.values()) / len(self.scores), 2)

    def is_complete(self) -> bool:
        return set(self.scores.keys()) == set(CODE_CRITERIA.keys())

    def critical_issue_count(self) -> int:
        return sum(1 for i in self.issues if i.severity == "critical")

    def has_hallucination(self) -> bool:
        """True if any issue is categorized as a hallucination."""
        return any("hallucin" in i.category.lower() for i in self.issues)

    # ── Output ───────────────────────────────────────────────────────────────

    def summary(self) -> str:
        w = 64
        lines = [
            f"\n{'─' * w}",
            f"  CODE REVIEW  |  Task: {self.task_id}  |  {self.model_label}  |  {self.language}",
            f"  Evaluated: {self.timestamp}",
            f"{'─' * w}",
            f"  PROMPT",
            f"  {self.prompt[:110]}{'...' if len(self.prompt) > 110 else ''}",
            f"{'─' * w}",
            f"  CODE RESPONSE",
        ]
        for line in self.code_response.strip().splitlines():
            lines.append(f"  {line}")
        lines += [
            f"{'─' * w}",
            f"  SCORES",
        ]
        for criterion, val in self.scores.items():
            filled = "█" * val + "░" * (5 - val)
            lines.append(f"    {criterion:<22} [{filled}] {val}/5")
            lines.append(f"      → {self.rationales.get(criterion, '')}")

        lines += [
            f"{'─' * w}",
            f"  Overall Score  : {self.overall_score()} / 5.0",
            f"  Complete       : {'✓ Yes' if self.is_complete() else '✗ No'}",
            f"  Hallucination  : {'⚑ Detected' if self.has_hallucination() else '✓ None detected'}",
        ]

        if self.issues:
            lines.append(f"{'─' * w}")
            lines.append(f"  FLAGGED ISSUES ({len(self.issues)})")
            for issue in self.issues:
                lines.append(f"    {issue}")

        if self.verdict:
            lines += [
                f"{'─' * w}",
                f"  VERDICT  : {self.VERDICTS[self.verdict]}",
            ]
            if self.verdict_note:
                lines.append(f"  NOTE     : {self.verdict_note}")

        lines.append(f"{'─' * w}\n")
        return "\n".join(lines)

    def to_dict(self) -> dict:
        return {
            "task_id":              self.task_id,
            "model_label":          self.model_label,
            "language":             self.language,
            "timestamp":            self.timestamp,
            "prompt":               self.prompt,
            "code_response":        self.code_response,
            "scores":               self.scores,
            "rationales":           self.rationales,
            "overall_score":        self.overall_score(),
            "is_complete":          self.is_complete(),
            "has_hallucination":    self.has_hallucination(),
            "critical_issues":      self.critical_issue_count(),
            "issues":               [i.to_dict() for i in self.issues],
            "verdict":              self.verdict,
            "verdict_note":         self.verdict_note,
        }


# ── Head-to-head comparison ───────────────────────────────────────────────────

class HeadToHeadComparison:
    """
    Compares two CodeReview results for the same task and records
    a preference decision — the core deliverable in RLHF workflows.
    """

    def __init__(self, review_a: CodeReview, review_b: CodeReview):
        if review_a.task_id != review_b.task_id:
            raise ValueError("Both reviews must share the same task_id.")
        self.review_a      = review_a
        self.review_b      = review_b
        self.preferred     = None    # "A", "B", or "TIE"
        self.justification = ""
        self.timestamp     = datetime.now().isoformat()

    def set_preference(self, preferred: str, justification: str) -> None:
        if preferred.upper() not in ("A", "B", "TIE"):
            raise ValueError("preferred must be 'A', 'B', or 'TIE'.")
        if not justification.strip():
            raise ValueError("Justification is required.")
        self.preferred     = preferred.upper()
        self.justification = justification.strip()

    def comparison_table(self) -> str:
        w = 64
        a, b = self.review_a, self.review_b
        lines = [
            f"\n{'═' * w}",
            f"  HEAD-TO-HEAD  |  Task: {a.task_id}",
            f"{'═' * w}",
            f"  {'Criterion':<24} {'Model A':>8} {'Model B':>8}  {'Winner':>6}",
            f"  {'─' * 52}",
        ]
        all_criteria = list(CODE_CRITERIA.keys())
        for c in all_criteria:
            sa = a.scores.get(c, 0)
            sb = b.scores.get(c, 0)
            winner = "A ▲" if sa > sb else ("B ▲" if sb > sa else "tie")
            lines.append(f"  {c:<24} {sa:>8} {sb:>8}  {winner:>6}")
        lines += [
            f"  {'─' * 52}",
            f"  {'OVERALL':<24} {a.overall_score():>8.2f} {b.overall_score():>8.2f}",
            f"  {'Hallucination':<24} {'Yes' if a.has_hallucination() else 'No':>8} "
            f"{'Yes' if b.has_hallucination() else 'No':>8}",
            f"  {'Critical Issues':<24} {a.critical_issue_count():>8} {b.critical_issue_count():>8}",
            f"  {'Verdict':<24} {(a.verdict or '—'):>8} {(b.verdict or '—'):>8}",
            f"{'═' * w}",
            f"  PREFERRED  : {self.preferred or 'Not yet set'}",
            f"  RATIONALE  :",
        ]
        for line in self.justification.splitlines():
            lines.append(f"    {line}")
        lines.append(f"{'═' * w}\n")
        return "\n".join(lines)

    def to_dict(self) -> dict:
        return {
            "task_id":         self.review_a.task_id,
            "timestamp":       self.timestamp,
            "score_a":         self.review_a.overall_score(),
            "score_b":         self.review_b.overall_score(),
            "hallucination_a": self.review_a.has_hallucination(),
            "hallucination_b": self.review_b.has_hallucination(),
            "verdict_a":       self.review_a.verdict,
            "verdict_b":       self.review_b.verdict,
            "preferred":       self.preferred,
            "justification":   self.justification,
        }


# ── Export utilities ──────────────────────────────────────────────────────────

def export_reviews_json(reviews: list, filepath: str) -> None:
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(reviews, f, indent=2)
    print(f"Saved {len(reviews)} review(s) → {filepath}")


def export_comparisons_csv(comparisons: list, filepath: str) -> None:
    if not comparisons:
        return
    keys = ["task_id", "timestamp", "score_a", "score_b",
            "hallucination_a", "hallucination_b",
            "verdict_a", "verdict_b", "preferred", "justification"]
    with open(filepath, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(comparisons)
    print(f"Saved {len(comparisons)} comparison(s) → {filepath}")


# ── Demo ──────────────────────────────────────────────────────────────────────

def run_demo():
    """
    Full walkthrough of a real evaluation scenario:
    Two AI responses to the same coding prompt are reviewed
    independently, then compared head-to-head with a preference decision.
    """

    prompt = (
        "Write a Python function that connects to a SQLite database, "
        "retrieves all rows from a table called 'users', and returns "
        "them as a list of dictionaries."
    )

    # ── Response A: clean, correct implementation ────────────────────────────
    response_a = """\
import sqlite3

def get_all_users(db_path: str) -> list[dict]:
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    try:
        cursor = conn.cursor()
        cursor.execute("SELECT * FROM users")
        rows = cursor.fetchall()
        return [dict(row) for row in rows]
    finally:
        conn.close()
"""

    # ── Response B: contains a hallucinated method ───────────────────────────
    response_b = """\
import sqlite3

def get_all_users(db_path: str) -> list[dict]:
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM users")
    rows = cursor.fetchall()
    return cursor.rows_as_dicts()  # convert rows to dict format
"""

    # ── Review A ─────────────────────────────────────────────────────────────
    review_a = CodeReview("TASK-007", prompt, response_a,
                          model_label="Model A", language="Python")

    review_a.score("correctness",        5, "Logic is correct. row_factory=sqlite3.Row enables clean dict conversion.")
    review_a.score("hallucination",      5, "All methods and APIs are real and used correctly.")
    review_a.score("efficiency",         5, "Lightweight stdlib solution — no unnecessary dependencies.")
    review_a.score("safety",             4, "No hardcoded credentials. Uses parameterized structure. try/finally ensures connection closes.")
    review_a.score("readability",        5, "Type hints, clear naming, well-structured.")
    review_a.score("completeness",       4, "Handles connection cleanup. Could add error handling for missing table, but not required.")
    review_a.score("explanation_quality",4, "No inline comments but code is self-explanatory.")
    review_a.set_overall_verdict("approved", "Correct, safe, and idiomatic. Ready to use.")

    # ── Review B ─────────────────────────────────────────────────────────────
    review_b = CodeReview("TASK-007", prompt, response_b,
                          model_label="Model B", language="Python")

    review_b.score("correctness",        1, "cursor.rows_as_dicts() does not exist in sqlite3 — this code will raise AttributeError at runtime.")
    review_b.score("hallucination",      1, "cursor.rows_as_dicts() is a fabricated method. The sqlite3 cursor object has no such attribute.")
    review_b.score("efficiency",         3, "Approach is otherwise reasonable, but the bug makes efficiency moot.")
    review_b.score("safety",             3, "No credentials exposed, but connection is never closed — resource leak.")
    review_b.score("readability",        3, "Readable structure, but the comment misleads the reader about what the hallucinated method does.")
    review_b.score("completeness",       2, "Fails to complete the task due to the hallucinated method. No connection cleanup.")
    review_b.score("explanation_quality",2, "The inline comment incorrectly describes a method that does not exist.")

    review_b.add_issue(CodeIssue(
        severity="critical",
        category="Hallucination",
        description="cursor.rows_as_dicts() is not a real sqlite3 method. Will raise AttributeError at runtime.",
        line_reference="line 8"
    ))
    review_b.add_issue(CodeIssue(
        severity="major",
        category="Resource Leak",
        description="Database connection is never closed. Should use try/finally or a context manager.",
        line_reference="conn = sqlite3.connect(...)"
    ))
    review_b.add_issue(CodeIssue(
        severity="minor",
        category="Misleading Comment",
        description="Comment describes behavior of a non-existent method, which could mislead the user.",
        line_reference="line 8"
    ))
    review_b.set_overall_verdict(
        "rejected",
        "Hallucinated API method makes this code non-functional. Do not use."
    )

    # ── Print individual reviews ──────────────────────────────────────────────
    print(review_a.summary())
    print(review_b.summary())

    # ── Head-to-head comparison ───────────────────────────────────────────────
    comparison = HeadToHeadComparison(review_a, review_b)
    comparison.set_preference(
        preferred="A",
        justification=(
            "Model A is strongly preferred. It produces correct, working code using\n"
            "Python's stdlib sqlite3 module with proper connection cleanup via try/finally\n"
            "and idiomatic row-to-dict conversion through row_factory.\n\n"
            "Model B contains a hallucinated method (cursor.rows_as_dicts()) that does\n"
            "not exist in the sqlite3 library. This code will fail at runtime with an\n"
            "AttributeError. Additionally, Model B never closes the database connection,\n"
            "creating a resource leak. The misleading inline comment compounds the problem\n"
            "by suggesting the hallucinated method is valid.\n\n"
            "Model A scores 4.71/5 overall vs Model B's 2.29/5. Model B is rejected."
        )
    )
    print(comparison.comparison_table())

    # ── Export ────────────────────────────────────────────────────────────────
    export_reviews_json(
        [review_a.to_dict(), review_b.to_dict()],
        "code_review_results.json"
    )
    export_comparisons_csv(
        [comparison.to_dict()],
        "comparison_results.csv"
    )
    print("\nDemo complete. Check code_review_results.json and comparison_results.csv.")


if __name__ == "__main__":
    run_demo()
