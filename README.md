# Intelligent Conversational AI System 🤖

> LLM-powered customer support chatbot with conversation memory and an adaptive feedback loop for continuous prompt improvement.

## The problem I was solving

Most chatbot demos are stateless — they forget what you said two messages ago. Real customer support conversations aren't like that. A customer might say "I want to dispute a charge" → "It was last Tuesday" → "The one for $49" — each message only makes sense with context.

This project builds a stateful conversational AI that maintains a rolling context window, and more importantly, learns from bad responses through a structured feedback loop.

## Architecture

```
User Message
    ↓
ConversationBufferWindowMemory (last 5 turns)
    ↓
PromptTemplate (system prompt + history + current message)
    ↓
LLM (flan-t5-base via HuggingFace)
    ↓
Response
    ↓
Feedback Collection (1-5 rating + optional comment)
    ↓
feedback_log.json (persistent, reviewed to improve prompt)
```

## The Adaptive Feedback Loop

This is what separates this from a basic LangChain demo.

After each response, the user can rate it 1–5. Low-rated responses (1–2) get flagged and logged with their full context. I reviewed these periodically and found repeating failure patterns:

1. **Verbosity problem** — the model gave 3-paragraph answers to yes/no questions. Fix: added "Be concise" to the system prompt.
2. **Hallucinated numbers** — when asked about specific balances, the model made up figures. Fix: added "If you don't know specific account details, say so."
3. **Context loss** — after 3+ turns, the model forgot earlier context. Fix: increased memory window from 3 to 5 turns.

This is a manual, lightweight version of what RLHF does — using human signal to identify and fix failure modes.

## Setup

```bash
git clone https://github.com/yourusername/conversational-ai
cd conversational-ai

python -m venv venv
venv\Scripts\activate

pip install -r requirements.txt
python src/chatbot.py
```

## Example Conversation

```
You: I want to check my insurance claim status
Assistant: I'd be happy to help with your claim status. Could you share your claim reference number?

You: It's CLM-2024-8821
Assistant: Thank you. I'm looking up claim CLM-2024-8821. Is there a specific aspect of the claim you'd like to know about — current status, next steps, or expected timeline?

You: When will it be resolved?
Assistant: Based on our standard processing timeline, claims typically resolve within 15 business days of submission. If your claim was submitted recently, you're likely in the verification stage. Is there anything else I can clarify?
```

## What I'd improve

- Replace flan-t5 with a proper instruction-tuned model (Mistral-7B-Instruct) for much better conversational quality
- Add intent classification as a pre-step — route "billing" vs "claims" vs "account" queries to specialised sub-prompts
- Build a proper frontend (React) instead of CLI
- Move the feedback loop to a proper database for analysis at scale

## Stack

Python | LangChain | HuggingFace Transformers | ConversationBufferWindowMemory
