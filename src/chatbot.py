"""
chatbot.py — Conversational AI system with adaptive feedback loop

Built on top of LangChain with prompt engineering for dynamic,
context-aware responses. The "adaptive feedback loop" means the
system tracks which responses users rate poorly and adjusts the
prompt strategy accordingly — a lightweight RLHF-style approach
without actual reinforcement learning.
"""

import json
import os
from datetime import datetime
from pathlib import Path
from langchain_community.llms import HuggingFacePipeline
from langchain.prompts import PromptTemplate
from langchain.memory import ConversationBufferWindowMemory
from langchain.chains import ConversationChain
from transformers import pipeline as hf_pipeline


FEEDBACK_LOG = "feedback_log.json"
LLM_MODEL = "google/flan-t5-base"

# Base system prompt — refined through iteration
# The key additions vs a naive prompt:
#   1. Explicit persona (customer support context)
#   2. Instruction to ask clarifying questions
#   3. Instruction to be concise — verbose answers lose users
BASE_PROMPT = """You are a helpful customer support AI assistant for a financial services company.
You are professional, concise, and always clarify when a question is ambiguous.
If you don't know something, say so rather than guessing.

Current conversation:
{history}

Customer: {input}
Assistant:"""


class ConversationalAI:
    def __init__(self):
        self.llm = self._load_llm()
        self.memory = ConversationBufferWindowMemory(k=5)  # remember last 5 turns
        self.prompt = PromptTemplate(
            input_variables=["history", "input"],
            template=BASE_PROMPT,
        )
        self.chain = ConversationChain(
            llm=self.llm,
            memory=self.memory,
            prompt=self.prompt,
            verbose=False,
        )
        self.session_log = []
        self.feedback_data = self._load_feedback()

    def _load_llm(self):
        pipe = hf_pipeline(
            "text2text-generation",
            model=LLM_MODEL,
            max_new_tokens=200,
            device=-1,
        )
        return HuggingFacePipeline(pipeline=pipe)

    def _load_feedback(self) -> list:
        """Load historical feedback to inform prompt adjustments."""
        if Path(FEEDBACK_LOG).exists():
            with open(FEEDBACK_LOG) as f:
                return json.load(f)
        return []

    def respond(self, user_input: str) -> str:
        """Generate a response and log the interaction."""
        response = self.chain.predict(input=user_input)

        # Log every turn for feedback analysis
        turn = {
            "timestamp": datetime.now().isoformat(),
            "user": user_input,
            "assistant": response,
            "feedback": None,  # filled in by collect_feedback()
        }
        self.session_log.append(turn)
        return response

    def collect_feedback(self, rating: int, comment: str = ""):
        """
        Collect user feedback on the last response.
        Rating: 1 (bad) to 5 (great)
        
        This is the "adaptive feedback loop" — poor responses get logged,
        and I periodically review them to identify prompt failure patterns.
        Common patterns I found:
          - Model gave too long an answer for simple yes/no questions
          - Model made up specific numbers when asked about account balances
          - Model lost context after 3+ turns (fixed by increasing k in memory)
        """
        if not self.session_log:
            return

        last_turn = self.session_log[-1]
        last_turn["feedback"] = {"rating": rating, "comment": comment}

        # Append to persistent feedback log
        self.feedback_data.append(last_turn)
        with open(FEEDBACK_LOG, "w") as f:
            json.dump(self.feedback_data, f, indent=2)

        if rating <= 2:
            print("[feedback] Low rating logged. This will be reviewed for prompt improvement.")

    def get_feedback_summary(self) -> dict:
        """Summarise feedback data to identify improvement areas."""
        if not self.feedback_data:
            return {"total": 0, "avg_rating": None}

        rated = [t for t in self.feedback_data if t.get("feedback")]
        if not rated:
            return {"total": len(self.feedback_data), "avg_rating": None}

        ratings = [t["feedback"]["rating"] for t in rated]
        low_rated = [t for t in rated if t["feedback"]["rating"] <= 2]

        return {
            "total_interactions": len(self.feedback_data),
            "rated_interactions": len(rated),
            "avg_rating": sum(ratings) / len(ratings),
            "low_rated_count": len(low_rated),
            "low_rated_examples": low_rated[:3],  # first 3 failures for review
        }


def main():
    global BASE_PROMPT

    print("Conversational AI System — Financial Support Demo")
    print("Type 'feedback' after any response to rate it. 'quit' to exit.\n")

    bot = ConversationalAI()

    # Trigger the optimizer periodically rather than on every turn.
    OPTIMIZE_EVERY_N_FEEDBACKS = 5
    feedback_count = 0

    while True:
        user_input = input("You: ").strip()

        if user_input.lower() in ("quit", "exit"):
            summary = bot.get_feedback_summary()
            print(f"\nSession summary: {summary}")
            break

        if user_input.lower() == "feedback":
            try:
                rating = int(input("Rate last response (1-5): "))
                comment = input("Comment (optional): ")
                bot.collect_feedback(rating, comment)
                print("Feedback logged.")
                feedback_count += 1

                if feedback_count % OPTIMIZE_EVERY_N_FEEDBACKS == 0:
                    from prompt_optimizer import run_optimizer

                    new_prompt = run_optimizer(BASE_PROMPT)
                    if new_prompt:
                        BASE_PROMPT = new_prompt  # hot-swap, no restart needed
                        bot.prompt.template = new_prompt
            except ValueError:
                print("Invalid rating.")
            continue

        if not user_input:
            continue

        response = bot.respond(user_input)
        print(f"\nAssistant: {response}\n")


if __name__ == "__main__":
    main()



