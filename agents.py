"""Two communicating Groq agents: Answerer (Agent 1) and Checker (Agent 2)."""

import json
from groq import Groq

from config import GROQ_API_KEY, GROQ_MODEL


def get_groq_client() -> Groq:
    """Create a Groq client after validating the API key."""
    if not GROQ_API_KEY or GROQ_API_KEY == "your_groq_api_key_here":
        raise ValueError(
            "GROQ_API_KEY is not set. Copy .env.example to .env and add your Groq API key."
        )
    return Groq(api_key=GROQ_API_KEY)


class AnswererAgent:
    """Agent 1: Answers policy questions using only the 3 retrieved chunks and cites pages."""

    SYSTEM_PROMPT = (
        "You are Agent 1 (The Answerer), a strict policy assistant.\n"
        "Rules:\n"
        "1. Answer the user's question using ONLY the provided policy chunks.\n"
        "2. Cite the exact page number after every factual statement, e.g. (Page 2).\n"
        "3. Do NOT invent rules, numbers, or exceptions not explicitly stated in the chunks.\n"
        "4. If the chunks do not contain enough information, reply: "
        "'I cannot find this information in the provided policy excerpts.'\n"
        "5. If you receive feedback from Agent 2 (The Checker), rewrite your answer to fix every issue."
    )

    def __init__(self, client: Groq | None = None, model: str = GROQ_MODEL) -> None:
        self.client = client or get_groq_client()
        self.model = model

    def generate_answer(
        self,
        question: str,
        chunks_text: str,
        previous_answer: str | None = None,
        checker_feedback: str | None = None,
    ) -> str:
        """Generate or revise an answer grounded in the retrieved chunks."""
        user_content = (
            f"Question:\n{question}\n\n"
            f"Retrieved Policy Chunks:\n{chunks_text}\n"
        )
        if previous_answer and checker_feedback:
            user_content += (
                f"\nYour Previous Answer:\n{previous_answer}\n\n"
                f"Feedback from Agent 2 (Checker):\n{checker_feedback}\n\n"
                "Please produce a corrected answer that resolves all issues."
            )

        response = self.client.chat.completions.create(
            model=self.model,
            temperature=0.2,
            messages=[
                {"role": "system", "content": self.SYSTEM_PROMPT},
                {"role": "user", "content": user_content},
            ],
        )
        return (response.choices[0].message.content or "").strip()


class CheckerAgent:
    """Agent 2: Verifies every statement and citation in Agent 1's answer against the same chunks."""

    SYSTEM_PROMPT = (
        "You are Agent 2 (The Checker), a strict fact-checking auditor.\n"
        "Your job is to verify EVERY statement and EVERY page citation in Agent 1's answer "
        "against the exact same retrieved policy chunks.\n"
        "Return ONLY valid JSON with this schema:\n"
        "{\n"
        '  "approved": true or false,\n'
        '  "statement_checks": [\n'
        '    {"statement": "...", "supported": true or false, "reason": "..."}\n'
        "  ],\n"
        '  "issues": ["list of specific unsupported claims or wrong page citations"],\n'
        '  "feedback": "clear instructions for Agent 1 to fix the issues, or empty string if approved"\n'
        "}\n"
        "Set approved=false if ANY statement is unsupported, exaggerated, or cites the wrong page.\n"
        "If Agent 1 states that the provided policy excerpts do not contain enough information to answer "
        "the question, verify that the chunks truly do not answer it; if so, set approved=true."
    )

    def __init__(self, client: Groq | None = None, model: str = GROQ_MODEL) -> None:
        self.client = client or get_groq_client()
        self.model = model

    def verify_answer(self, question: str, chunks_text: str, draft_answer: str) -> dict:
        """Check every statement in draft_answer against chunks_text."""
        user_content = (
            f"Question:\n{question}\n\n"
            f"Retrieved Policy Chunks:\n{chunks_text}\n\n"
            f"Agent 1's Answer to Verify:\n{draft_answer}"
        )

        response = self.client.chat.completions.create(
            model=self.model,
            temperature=0.0,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": self.SYSTEM_PROMPT},
                {"role": "user", "content": user_content},
            ],
        )
        raw = (response.choices[0].message.content or "{}").strip()
        try:
            result = json.loads(raw)
        except json.JSONDecodeError:
            return {
                "approved": False,
                "statement_checks": [],
                "issues": ["Checker returned invalid JSON."],
                "feedback": "Ensure every claim is strictly supported and clearly cited.",
            }

        return {
            "approved": bool(result.get("approved", False)),
            "statement_checks": result.get("statement_checks", []),
            "issues": result.get("issues", []),
            "feedback": result.get("feedback", ""),
        }
