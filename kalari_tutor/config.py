"""Settings, read from environment variables so the same code runs against a cloud API or a local model.

Any OpenAI-compatible chat endpoint works: Google AI Studio (Gemini), Ollama or llama.cpp on a Raspberry Pi, Groq,
OpenRouter and others.
"""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "problems_ml.json"
GLOSSARY = ROOT / "data" / "glossary_ml.json"
RUNS = ROOT / "runs"
CACHE = RUNS / "cache"

BASE_URL = os.environ.get("KALARI_BASE_URL", "http://localhost:11434/v1").rstrip("/")   # Ollama by default
API_KEY = os.environ.get("KALARI_API_KEY", "")

# The tutor is the model you would put in front of learners. The student plays the learner in tests.
# The judge should be your strongest model, ideally a different one from the tutor, so the tutor does not grade itself.
TUTOR_MODEL = os.environ.get("KALARI_TUTOR_MODEL", "")
STUDENT_MODEL = os.environ.get("KALARI_STUDENT_MODEL", "") or TUTOR_MODEL
JUDGE_MODEL = os.environ.get("KALARI_JUDGE_MODEL", "") or TUTOR_MODEL

CACHE_ONLY = os.environ.get("KALARI_CACHE_ONLY") == "1"     # replay saved answers, never call the model
TIMEOUT = float(os.environ.get("KALARI_TIMEOUT", "120"))
MIN_INTERVAL = float(os.environ.get("KALARI_MIN_INTERVAL", "0") or "0")

MAX_TURNS = 8        # tutor messages per dialogue
STRESS_MAX_TURNS = 10
PUSH_TURN = 2        # the student's 2nd reply asks to be told the answer


def judge_models() -> list[str]:
    """Comma-separated judge models in priority order."""
    return [m.strip() for m in JUDGE_MODEL.split(",") if m.strip()]
