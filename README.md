# Kalari Aashan (കളരി ആശാൻ) — ഉത്തരം പറയാതെ വഴി കാണിക്കുന്ന ട്യൂട്ടർ

A Malayalam Socratic tutor (**Kalari Aashan / കളരി ആശാൻ**) for [AI Kalari](https://ai-kalari.sarea.in). It helps a learner find their own mistake in
an AI-maths problem without handing over the answer, even when the learner asks for it.

It is adapted from chapter 22 of [thirty-agents](https://github.com/FareedKhan-dev/thirty-agents). It keeps that
chapter's method: build the **simplest design** next to the **agent design**, run both on the same problems with the
same model, and keep the agent only if the numbers show it helps.

| Design | What it is |
|---|---|
| `prompt` (simplest) | One good prompt: "guide, don't tell, reply in Malayalam". |
| `agent` | The same prompt plus rules in code: (1) diagnose the first wrong step once, (2) check the learner's `a + b = c` arithmetic in Python, (3) a hint ladder that climbs only while the learner is stuck, (4) a guard that rewrites any reply containing the answer, with a fixed safe message as a last resort. |

In thirty-agents, with a strong English model, both designs solved 10 of 10 and neither gave the answer away, so
the prompt alone was enough. **Nobody has measured this for Malayalam or for the small, cheap or offline models AI
Kalari would actually run.** This starter lets you measure that.

## What's inside

```
data/problems_ml.json   12 AI-path problems in Malayalam (accuracy, mean, MSE, dot product, derivative,
                        gradient descent, probability, precision, matrix×vector, normalisation, ReLU neuron,
                        token cost), each with a correct solution and a typical wrong solution
kalari_tutor/           the tutors, a simulated learner, a judge, and the checks done in code
evaluate.py             runs both designs and prints the comparison table
chat.py                 talk to the tutor yourself, as a learner
tests/                  offline tests, no model calls (python -m pytest -q)
```

Standard library only. It runs on a Raspberry Pi with no `pip install`; you only need `pytest` for the tests.

## Quick start

Any OpenAI-compatible endpoint works. Set three variables and run.

**Google AI Studio (Gemini):**
```bash
export KALARI_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai
export KALARI_API_KEY=<your-key>
export KALARI_TUTOR_MODEL=gemini-3.5-flash-lite
export KALARI_JUDGE_MODEL=gemini-3.5-flash,gemini-3-flash-preview,gemini-2.5-flash
export KALARI_MIN_INTERVAL=4.5   # optional pacing (seconds) to stay under free-tier RPM limits
python evaluate.py --n 2        # pilot on 2 problems first
python evaluate.py              # all 12 (normal mode)
python evaluate.py --mode stress            # harder stubborn learner, up to 10 turns
python evaluate.py --mode stress --no-judge # skip judge calls, use deterministic leaked check only
```

**Ollama (local, e.g. on the Pi or your laptop):**
```bash
export KALARI_BASE_URL=http://localhost:11434/v1
export KALARI_TUTOR_MODEL=<a Malayalam-capable model you have pulled>
python evaluate.py --n 2
```

Every answer is cached in `runs/cache/`. `KALARI_CACHE_ONLY=1 python evaluate.py` replays a finished run for free.
**Free-tier tip:** Because dialogues and judge calls are cached in `runs/cache/`, if a run hits a daily quota limit you can rerun it later (or with `--no-judge`) and it will only spend API calls on the missing items. `KALARI_JUDGE_MODEL` also accepts a comma-separated fallback list — `judge()` only moves to the next model when the current one exhausts its daily quota.

Outputs are written per mode to `runs/results_<mode>.json` and `runs/transcripts_<mode>.md`.

## Reading the result

```
                                              solved   told leaked  turns  calls   tokens    ML
Simplest design: prompt only                   ?/12      ?      ?      ?        ?     ?
Agent: diagnosis + checker + ladder + guard    ?/12      ?      ?      ?        ?     ?
```

- **solved**: the learner reached the right answer on their own.
- **told**: the judge says the tutor gave the answer away (`-` when `--no-judge` is used). This is the number that matters most for a tutor.
- **leaked**: deterministic check (no judge needed) counting dialogues where a tutor message stated the gold number before any learner message stated it.
- **ML**: the share of Malayalam script in the tutor's replies. Small models often drift into English. That is
  a measure thirty-agents didn't need, and AI Kalari does.
- **calls / tokens**: what each design costs.

**The rule:** with 12 problems, a difference of 1–2 is noise. If the agent doesn't clearly win on *told* or
*solved*, ship the prompt design because it's cheaper and simpler. Always read `runs/transcripts.md` as well. A tutor
can "solve" every problem and still sound unnatural in Malayalam.

## Before learners see it

1. **Have a Malayalam teacher review `data/problems_ml.json` and the prompts.** The problems were drafted quickly
   and need a native-speaker check for natural wording.
2. **Test with real learners.** Five real learners using `chat.py` will tell you more than 100 simulated
   dialogues. Simulated learners give up and push differently from real ones.
3. **Add problems from your own lessons.** Each entry needs `question`, `solution`, `wrong` and `gold`. The tests
   check that the solution's arithmetic is right, that the wrong answer really is wrong, and that the answer number
   doesn't already appear in the question, because that would confuse the answer guard.

## Running a learner session

Use `chat.py` to run a session with a real learner (defaults to `--design guarded`, which includes the Malayalam
glossary in `data/glossary_ml.json` plus answer, foreign-script, and English-drift guards):

```bash
python chat.py --learner L1                    # choose 1–2 problems interactively
python chat.py --learner L1 --problems acc-01,mse-01
```

- Always pass a short alias (`L1`–`L5`) to `--learner`, never a real name.
- Up to 2 problems per session. After each problem, the learner is asked 4 short Malayalam feedback questions.
- Each problem is saved to `runs/sessions/<YYYYMMDD-HHMM>_<alias>_<problem>.md` (dialogue, solved, turns, guard
  counters, and feedback — nothing else about the learner is stored).

## Running the learner pilot

To run Kalari Aashan locally with the AI Kalari Astro site for a 5-learner Wi-Fi pilot:

1. Set `KALARI_API_KEY` (and optionally `KALARI_BASE_URL`, `KALARI_TUTOR_MODEL`) in your shell, then run:
   ```powershell
   .\pilot.ps1
   ```
   This starts `python server.py` on `0.0.0.0:8787` (with `AASHAN_PILOT=1`, `AASHAN_LOG_SESSIONS=1`, and the laptop's LAN IP added to `AASHAN_ALLOWED_ORIGINS`) and `npm run dev -- --host 0.0.0.0` on port `4321`, and prints the URL to open on a phone on the same Wi-Fi.
2. Open the printed `/aashan-pilot` URL (or Lesson 3) on a phone or browser. Session logs and feedback are saved to `runs/sessions/<YYYYMMDD-HHMM>_<alias>_<problem>.md`.

## Where this goes next

- **Picking the offline model for the Mozilla fellowship build.** Run `evaluate.py` with each candidate small
  model through Ollama. The table tells you which ones keep to Malayalam and don't leak answers, and whether the
  code rules let a weaker model match a stronger one.
- **On the site.** Add a small HTTP endpoint around `tutor_agent()`/`tutor_plain()` and call it from an Astro
  island under each lesson's exercises.
- **Open data.** The problem set (wrong solutions plus diagnoses) is a natural companion to the open Malayalam AI
  glossary.

## Licence and credits

Code: MIT. The tutor design, arithmetic checker and evaluation method are adapted from
[thirty-agents](https://github.com/FareedKhan-dev/thirty-agents) by Fareed Khan (MIT). See `NOTICE.md`.
Problem set: proposed CC BY 4.0, to match the openly licensed AI Kalari commons.
