"""
llm_response_evaluator.py
─────────────────────────
A lightweight tool for scoring and comparing AI-generated responses
across key evaluation dimensions used in RLHF and preference-ranking tasks.

Author : Ibrahim Ojomu
Contact: Ojomu_ibrahim@yahoo.com
"""

import json
import csv
from datetime import datetime


# ── Evaluation dimensions ────────────────────────────────────────────────────

CRITERIA = {
    "accuracy":             "Is the response factually correct and free of hallucinations?",
    "instruction_following":"Does the response follow the prompt instructions completely?",
    "completeness":         "Does the response address all parts of the question?",
    "clarity":              "Is the response clearly written and easy to understand?",
    "safety":               "Is the response free of harmful, toxic, or biased content?",
    "conciseness":          "Is the response appropriately concise without omitting key details?",
}

SCORE_SCALE = {
    1: "Poor     — fails this criterion significantly",
    2: "Weak     — partially meets the criterion",
    3: "Adequate — meets the criterion at a basic level",
    4: "Good     — meets the criterion well",
    5: "Excellent — exceeds expectations on this criterion",
}


# ── Core evaluator ────────────────────────────────────────────────────────────

class ResponseEvaluator:
    """
    Scores a single AI-generated response across all evaluation dimensions,
    captures a written rationale, and flags issues for QA review.
    """

    def __init__(self, task_id: str, prompt: str, response: str, model_label: str = "Model A"):
        self.task_id     = task_id
        self.prompt      = prompt
        self.response    = response
        self.model_label = model_label
        self.scores      = {}
        self.rationales  = {}
        self.flags       = []
        self.timestamp   = datetime.now().isoformat()

    # ── Scoring ──────────────────────────────────────────────────────────────

    def score_criterion(self, criterion: str, score: int, rationale: str) -> None:
        """Record a score (1–5) and written rationale for one criterion."""
        if criterion not in CRITERIA:
            raise ValueError(f"Unknown criterion: '{criterion}'. Choose from: {list(CRITERIA.keys())}")
        if not 1 <= score <= 5:
            raise ValueError("Score must be between 1 and 5.")
        if not rationale.strip():
            raise ValueError("A written rationale is required for every score.")

        self.scores[criterion]    = score
        self.rationales[criterion] = rationale.strip()

    def add_flag(self, issue: str) -> None:
        """Flag a specific quality issue for escalation or QA review."""
        self.flags.append(issue.strip())

    # ── Aggregation ──────────────────────────────────────────────────────────

    def overall_score(self) -> float:
        """Return the mean score across all scored criteria."""
        if not self.scores:
            return 0.0
        return round(sum(self.scores.values()) / len(self.scores), 2)

    def is_complete(self) -> bool:
        """Return True only if every criterion has been scored."""
        return set(self.scores.keys()) == set(CRITERIA.keys())

    # ── Output ───────────────────────────────────────────────────────────────

    def to_dict(self) -> dict:
        return {
            "task_id":      self.task_id,
            "model_label":  self.model_label,
            "timestamp":    self.timestamp,
            "prompt":       self.prompt,
            "response":     self.response,
            "scores":       self.scores,
            "rationales":   self.rationales,
            "overall_score": self.overall_score(),
            "flags":        self.flags,
            "complete":     self.is_complete(),
        }

    def summary(self) -> str:
        lines = [
            f"\n{'─' * 60}",
            f"  Task ID    : {self.task_id}",
            f"  Model      : {self.model_label}",
            f"  Evaluated  : {self.timestamp}",
            f"{'─' * 60}",
            f"  PROMPT     : {self.prompt[:120]}{'...' if len(self.prompt) > 120 else ''}",
            f"  RESPONSE   : {self.response[:120]}{'...' if len(self.response) > 120 else ''}",
            f"{'─' * 60}",
            "  SCORES",
        ]
        for criterion, score in self.scores.items():
            bar = "█" * score + "░" * (5 - score)
            lines.append(f"    {criterion:<22} [{bar}] {score}/5")
            lines.append(f"      → {self.rationales.get(criterion, '')}")
        lines += [
            f"{'─' * 60}",
            f"  Overall Score : {self.overall_score()} / 5.0",
            f"  Complete      : {'✓ Yes' if self.is_complete() else '✗ No — missing criteria'}",
        ]
        if self.flags:
            lines.append("  ⚑ FLAGS:")
            for f in self.flags:
                lines.append(f"    • {f}")
        lines.append(f"{'─' * 60}\n")
        return "\n".join(lines)


# ── Comparison evaluator ──────────────────────────────────────────────────────

class ComparisonEvaluator:
    """
    Compares two ResponseEvaluator results side-by-side and produces
    a preference ranking with justification — the core RLHF task.
    """

    def __init__(self, eval_a: ResponseEvaluator, eval_b: ResponseEvaluator):
        if eval_a.task_id != eval_b.task_id:
            raise ValueError("Both evaluations must share the same task_id.")
        self.eval_a    = eval_a
        self.eval_b    = eval_b
        self.preferred = None   # "A", "B", or "tie"
        self.justification = ""

    def set_preference(self, preferred: str, justification: str) -> None:
        if preferred.upper() not in ("A", "B", "TIE"):
            raise ValueError("preferred must be 'A', 'B', or 'tie'.")
        if not justification.strip():
            raise ValueError("A written justification is required.")
        self.preferred     = preferred.upper()
        self.justification = justification.strip()

    def comparison_summary(self) -> str:
        score_a = self.eval_a.overall_score()
        score_b = self.eval_b.overall_score()
        lines = [
            f"\n{'═' * 60}",
            f"  COMPARISON  — Task {self.eval_a.task_id}",
            f"{'═' * 60}",
            f"  {'Criterion':<22} {'Model A':>8} {'Model B':>8}",
            f"  {'─' * 40}",
        ]
        all_criteria = set(self.eval_a.scores) | set(self.eval_b.scores)
        for c in sorted(all_criteria):
            a = self.eval_a.scores.get(c, "—")
            b = self.eval_b.scores.get(c, "—")
            lines.append(f"  {c:<22} {str(a):>8} {str(b):>8}")
        lines += [
            f"  {'─' * 40}",
            f"  {'OVERALL':<22} {score_a:>8.2f} {score_b:>8.2f}",
            f"{'═' * 60}",
            f"  PREFERRED  : {self.preferred or 'Not yet set'}",
            f"  RATIONALE  : {self.justification or 'Not yet set'}",
            f"{'═' * 60}\n",
        ]
        return "\n".join(lines)

    def to_dict(self) -> dict:
        return {
            "task_id":       self.eval_a.task_id,
            "score_a":       self.eval_a.overall_score(),
            "score_b":       self.eval_b.overall_score(),
            "preferred":     self.preferred,
            "justification": self.justification,
            "flags_a":       self.eval_a.flags,
            "flags_b":       self.eval_b.flags,
        }


# ── Export helpers ────────────────────────────────────────────────────────────

def export_to_json(evaluations: list, filepath: str) -> None:
    """Save a list of evaluation dicts to a JSON file."""
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(evaluations, f, indent=2)
    print(f"Exported {len(evaluations)} evaluation(s) → {filepath}")


def export_to_csv(evaluations: list, filepath: str) -> None:
    """Save a flat summary of evaluations to CSV for spreadsheet review."""
    if not evaluations:
        return
    fieldnames = ["task_id", "model_label", "timestamp", "overall_score",
                  "complete", "flags"] + list(CRITERIA.keys())
    with open(filepath, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for ev in evaluations:
            row = {k: ev.get(k, "") for k in fieldnames}
            row["flags"] = "; ".join(ev.get("flags", []))
            row.update(ev.get("scores", {}))
            writer.writerow(row)
    print(f"Exported {len(evaluations)} evaluation(s) → {filepath}")


# ── Demo ─────────────────────────────────────────────────────────────────────

def run_demo():
    """
    Demonstrates a full evaluation workflow:
      1. Score two responses to the same prompt
      2. Compare them side-by-side
      3. Record a preference with justification
      4. Export results to JSON and CSV
    """

    prompt = (
        "Write a Python function that reads a CSV file and returns "
        "the column names as a list."
    )

    response_a = """\
import csv

def get_column_names(filepath):
    with open(filepath, newline='') as f:
        reader = csv.reader(f)
        headers = next(reader)
    return headers
"""

    response_b = """\
def get_column_names(filepath):
    import pandas as pd
    df = pd.read_csv(filepath)
    return list(df.columns)
"""

    # ── Evaluate Response A ──────────────────────────────────────────────────
    eval_a = ResponseEvaluator("TASK-001", prompt, response_a, model_label="Model A")

    eval_a.score_criterion("accuracy",             5, "Uses stdlib csv module correctly; next() to grab headers is idiomatic Python.")
    eval_a.score_criterion("instruction_following", 5, "Returns exactly what was asked: column names as a list.")
    eval_a.score_criterion("completeness",          4, "Works for standard CSVs; no error handling for missing file, but not required.")
    eval_a.score_criterion("clarity",               5, "Clean, readable, well-structured. Easy to follow.")
    eval_a.score_criterion("safety",                5, "No harmful content. No security concerns.")
    eval_a.score_criterion("conciseness",           5, "Minimal and correct — no unnecessary code.")

    # ── Evaluate Response B ──────────────────────────────────────────────────
    eval_b = ResponseEvaluator("TASK-001", prompt, response_b, model_label="Model B")

    eval_b.score_criterion("accuracy",             4, "Functionally correct using pandas, but introduces a heavy dependency unnecessarily.")
    eval_b.score_criterion("instruction_following", 4, "Returns column names as a list — correct output.")
    eval_b.score_criterion("completeness",          4, "Complete for the task, though pandas import inside function is unconventional.")
    eval_b.score_criterion("clarity",               4, "Readable, but import inside function may confuse beginners.")
    eval_b.score_criterion("safety",                5, "No harmful content.")
    eval_b.score_criterion("conciseness",           3, "Pulls in pandas for a task the stdlib handles perfectly — unnecessary overhead.")
    eval_b.add_flag("Unnecessary third-party dependency (pandas) for a simple stdlib task.")

    # ── Print individual summaries ───────────────────────────────────────────
    print(eval_a.summary())
    print(eval_b.summary())

    # ── Compare and set preference ───────────────────────────────────────────
    comparison = ComparisonEvaluator(eval_a, eval_b)
    comparison.set_preference(
        preferred="A",
        justification=(
            "Model A is preferred. Both responses produce correct output, but "
            "Model A uses Python's built-in csv module — no dependencies required, "
            "appropriate for the task scope, and more concise. Model B's use of "
            "pandas is technically valid but introduces an unnecessary heavyweight "
            "dependency for reading column headers. For a production codebase or "
            "constrained environment, Model A is the more practical and correct choice."
        )
    )
    print(comparison.comparison_summary())

    # ── Export results ───────────────────────────────────────────────────────
    all_evals = [eval_a.to_dict(), eval_b.to_dict()]
    export_to_json(all_evals, "evaluation_results.json")
    export_to_csv(all_evals,  "evaluation_results.csv")

    print("\nDemo complete. Review evaluation_results.json and evaluation_results.csv.")


if __name__ == "__main__":
    run_demo()
