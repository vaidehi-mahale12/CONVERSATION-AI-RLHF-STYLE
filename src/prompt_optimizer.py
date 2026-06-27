"""
prompt_optimizer.py — Automated Prompt Rewriter (Building Block)

Drop this alongside your chatbot.py and call it after collecting feedback.
It reads your existing feedback_log.json, clusters failure patterns,
and uses an LLM to rewrite your BASE_PROMPT automatically.

Architecture:
    feedback_log.json
          ↓
    PromptOptimizer.analyze_failures()   ← finds patterns in low-rated logs
          ↓
    PromptOptimizer.rewrite_prompt()     ← sends failures + current prompt to LLM
          ↓
    returns new improved prompt string   ← you decide whether to apply it
"""

import json
import os
from pathlib import Path
from datetime import datetime
from anthropic import Anthropic

# ── constants ────────────────────────────────────────────────────────────────
FEEDBACK_LOG      = "feedback_log.json"       # same file your chatbot writes to
PROMPT_HISTORY    = "prompt_history.json"     # audit trail of every rewrite
LOW_RATING_CUTOFF = 2                         # ratings ≤ this are "failures"
MIN_FAILURES      = 3                         # don't rewrite unless we have enough signal


# ── main class ───────────────────────────────────────────────────────────────
class PromptOptimizer:
    """
    Reads your feedback log, finds failure patterns,
    and rewrites your prompt using Claude as the optimizer.
    """

    def __init__(self, current_prompt: str):
        self.current_prompt = current_prompt
        self.client         = Anthropic()          # uses ANTHROPIC_API_KEY env var
        self.feedback_data  = self._load_feedback()
        self.prompt_history = self._load_prompt_history()

    # ── loaders ──────────────────────────────────────────────────────────────

    def _load_feedback(self) -> list:
        if Path(FEEDBACK_LOG).exists():
            with open(FEEDBACK_LOG) as f:
                return json.load(f)
        return []

    def _load_prompt_history(self) -> list:
        if Path(PROMPT_HISTORY).exists():
            with open(PROMPT_HISTORY) as f:
                return json.load(f)
        return []

    # ── analysis ─────────────────────────────────────────────────────────────

    def analyze_failures(self) -> dict:
        """
        Pull all low-rated interactions from the log.
        Returns a summary dict with failure examples + stats.
        """
        rated = [t for t in self.feedback_data if t.get("feedback")]
        failures = [
            t for t in rated
            if t["feedback"]["rating"] <= LOW_RATING_CUTOFF
        ]

        if not failures:
            return {"enough_signal": False, "reason": "No low-rated responses yet."}

        if len(failures) < MIN_FAILURES:
            return {
                "enough_signal": False,
                "reason": f"Only {len(failures)} failure(s) logged. Need at least {MIN_FAILURES} before rewriting."
            }

        # Build concise examples to send to the optimizer LLM
        examples = []
        for t in failures:
            examples.append({
                "user_message"     : t["user"],
                "bad_response"     : t["assistant"],
                "rating"           : t["feedback"]["rating"],
                "user_comment"     : t["feedback"].get("comment", ""),
            })

        all_ratings = [t["feedback"]["rating"] for t in rated]

        return {
            "enough_signal"  : True,
            "total_rated"    : len(rated),
            "failure_count"  : len(failures),
            "avg_rating"     : round(sum(all_ratings) / len(all_ratings), 2),
            "failure_examples": examples,
        }

    # ── core rewrite ─────────────────────────────────────────────────────────

    def rewrite_prompt(self) -> dict:
        """
        Main method. Analyzes failures and rewrites the prompt.

        Returns:
            {
                "success"       : bool,
                "new_prompt"    : str | None,
                "reasoning"     : str,
                "failure_count" : int,
            }
        """
        analysis = self.analyze_failures()

        if not analysis["enough_signal"]:
            return {
                "success"  : False,
                "new_prompt": None,
                "reasoning": analysis["reason"],
            }

        # Format failure examples for the optimizer prompt
        failures_text = ""
        for i, ex in enumerate(analysis["failure_examples"], 1):
            failures_text += f"""
Example {i}:
  User said    : {ex['user_message']}
  Bot replied  : {ex['bad_response']}
  Rating       : {ex['rating']}/5
  User comment : {ex['user_comment'] or 'none'}
"""

        # The meta-prompt — asking Claude to act as a prompt engineer
        optimizer_prompt = f"""You are an expert prompt engineer.

A chatbot is using this system prompt:
\"\"\"
{self.current_prompt}
\"\"\"

The following are real interactions where users gave a rating of {LOW_RATING_CUTOFF}/5 or lower:
{failures_text}

Your job:
1. Identify what is causing these failures (be specific — verbosity, hallucination, lost context, wrong tone, etc.)
2. Rewrite the system prompt to fix these issues without breaking what already works well.
3. Keep the same {{history}} and {{input}} placeholders — they are required by LangChain.

Respond ONLY in this JSON format, no markdown, no extra text:
{{
  "failure_patterns": ["pattern 1", "pattern 2"],
  "changes_made"    : ["change 1", "change 2"],
  "new_prompt"      : "the full rewritten prompt here"
}}"""

        # Call Claude
        response = self.client.messages.create(
            model      = "claude-sonnet-4-6",
            max_tokens = 1024,
            messages   = [{"role": "user", "content": optimizer_prompt}],
        )

        raw = response.content[0].text.strip()

        # Parse the JSON response
        result = json.loads(raw)

        new_prompt = result["new_prompt"]

        # Save to audit trail
        self._save_to_history(
            old_prompt      = self.current_prompt,
            new_prompt      = new_prompt,
            failure_patterns= result["failure_patterns"],
            changes_made    = result["changes_made"],
            failure_count   = analysis["failure_count"],
            avg_rating      = analysis["avg_rating"],
        )

        return {
            "success"         : True,
            "new_prompt"      : new_prompt,
            "failure_patterns": result["failure_patterns"],
            "changes_made"    : result["changes_made"],
            "failure_count"   : analysis["failure_count"],
            "reasoning"       : result["changes_made"],
        }

    # ── audit trail ──────────────────────────────────────────────────────────

    def _save_to_history(self, old_prompt, new_prompt, failure_patterns,
                         changes_made, failure_count, avg_rating):
        """Every rewrite is saved so you can roll back or review."""
        entry = {
            "timestamp"       : datetime.now().isoformat(),
            "avg_rating_before": avg_rating,
            "failure_count"   : failure_count,
            "failure_patterns": failure_patterns,
            "changes_made"    : changes_made,
            "old_prompt"      : old_prompt,
            "new_prompt"      : new_prompt,
        }
        self.prompt_history.append(entry)
        with open(PROMPT_HISTORY, "w") as f:
            json.dump(self.prompt_history, f, indent=2)
        print(f"[optimizer] Rewrite saved to {PROMPT_HISTORY}")


# ── how to plug this into your chatbot.py ────────────────────────────────────

def run_optimizer(current_prompt: str) -> str | None:
    """
    Call this function from chatbot.py whenever you want to
    trigger an automated prompt improvement.

    Returns the new prompt string if rewrite succeeded, else None.

    Usage in chatbot.py:
    ─────────────────────
        from prompt_optimizer import run_optimizer

        # After every N sessions, or when avg rating drops below threshold:
        new_prompt = run_optimizer(BASE_PROMPT)
        if new_prompt:
            BASE_PROMPT = new_prompt   # hot-swap the prompt
    """
    optimizer = PromptOptimizer(current_prompt)
    result    = optimizer.rewrite_prompt()

    if result["success"]:
        print("\n[optimizer] ✓ Prompt rewritten successfully.")
        print(f"  Failure patterns found : {result['failure_patterns']}")
        print(f"  Changes made           : {result['changes_made']}")
        print(f"  Based on               : {result['failure_count']} low-rated responses\n")
        return result["new_prompt"]
    else:
        print(f"[optimizer] Skipped — {result['reasoning']}")
        return None


# ── quick test (run this file directly to test) ───────────────────────────────

if __name__ == "__main__":
    # Paste your current BASE_PROMPT here to test
    CURRENT_PROMPT = """You are a helpful customer support AI assistant for a financial services company.
You are professional, concise, and always clarify when a question is ambiguous.
If you don't know something, say so rather than guessing.

Current conversation:
{history}

Customer: {input}
Assistant:"""

    new_prompt = run_optimizer(CURRENT_PROMPT)

    if new_prompt:
        print("─── NEW PROMPT ───────────────────────────────")
        print(new_prompt)
        print("──────────────────────────────────────────────")
