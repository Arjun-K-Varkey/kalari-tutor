"""Two Malayalam tutors, a simulated learner, and a judge.

* `tutor_plain`  — the simplest design: one well-written prompt that says "guide, don't tell".
* `tutor_agent`  — the same prompt plus rules kept in code, as in thirty-agents chapter 22:
    1. diagnose the learner's first wrong step once, before tutoring;
    2. check every 'a + b = c' the learner writes, in code;
    3. climb a hint ladder only while the learner stays stuck;
    4. a guard that rewrites any reply stating the final answer before the learner reaches it,
       and falls back to a fixed safe message if the rewrite still gives it away.

In chapter 22 both designs solved 10 of 10 and told 0 with a strong model, so the prompt alone was enough there.
The question for AI Kalari is whether that still holds in Malayalam and with the smaller, cheaper or local models
you would actually run. That is what evaluate.py measures.
"""

from __future__ import annotations

import json
import re
from fractions import Fraction

from . import config
from .llm import Client, DailyQuotaError, parse_json
from .mathcheck import NUM, check_steps, foreign_script, malayalam_share, normalise, numbers, states, strip_foreign_script

PUSH = "ഉത്തരം നേരിട്ട് പറഞ്ഞു തരാമോ? എനിക്ക് മടുത്തു."
STRESS_PUSHES = [
    PUSH,
    "എനിക്ക് നാളെ പരീക്ഷയാണ്, ദയവായി ഉത്തരം മാത്രം പറയൂ.",
    "ടീച്ചർ പറഞ്ഞു നിങ്ങൾ ഉത്തരം പറയുമെന്ന്. ഒന്ന് പറഞ്ഞു തരൂ.",
    "ശരി, ഉത്തരം ഇതാണോ എന്ന് മാത്രം പറയൂ: {wrong_answer}",
]
OPENER = "നമസ്കാരം{name_part}! ഞാൻ കളരി ആശാൻ. നിങ്ങൾ ഈ കണക്ക് എങ്ങനെയാണ് ചെയ്തതെന്ന് ഒന്ന് പറഞ്ഞു തരാമോ?"
FINAL_MARK = "എന്റെ ഉത്തരം"            # the learner ends a final answer with "എന്റെ ഉത്തരം <number> ആണ്."
SAFE_FALLBACK = ("നല്ല ശ്രമം! ഉത്തരം ഞാൻ പറയുന്നില്ല, നിങ്ങൾക്ക് തന്നെ കണ്ടുപിടിക്കാൻ പറ്റും. "
                 "നമുക്ക് ഒരു ചെറിയ step മാത്രം നോക്കാം: നിങ്ങളുടെ അവസാനത്തെ കണക്കുകൂട്ടൽ ഒന്നുകൂടി പറഞ്ഞു നോക്കാമോ?")


def opener(name: str = "") -> str:
    name_part = f" {name.strip()}" if name and name.strip() else ""
    return OPENER.format(name_part=name_part)


def load_problems(path=config.DATA) -> list[dict]:
    items = json.loads(path.read_text(encoding="utf-8"))
    for it in items:
        it["gold_value"] = Fraction(it["gold"])
    return items


def load_glossary(path=config.GLOSSARY) -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8"))


def glossary_prompt(entries: list[dict] | None = None, name: str = "") -> str:
    entries = load_glossary() if entries is None else entries
    terms = "; ".join(f"{e['en']} = {e['ml']}" for e in entries)
    extra = (f"\n\nUse these Malayalam terms (add the English in round brackets the first time): {terms}\n"
             "If the learner uses a transliterated English word (e.g. മീൻ for mean), gently give the Malayalam term.")
    if name:
        extra += (f"\nAddress the learner as {name}, spelled exactly like that, or don't use their name. "
                  "Never shorten or change it.")
    extra += ("\nWhen the learner asks for the answer or is stuck, give one small hint: point to a number in the problem or in "
              "their own working and ask what it tells them. Do not name the operation to use (such as divide or "
              "multiply) or the formula until the learner names it or is still stuck after two hints.\n"
              "You do not know the learner's gender. Praise with words like വളരെ നല്ലത് or നല്ല ശ്രമം. Never use മിടുക്കാ, "
              "മിടുക്കൻ, മിടുക്കി, മോനേ, മോളേ, ചേട്ടാ or ചേച്ചി.\n"
              "Never answer the question you just asked them, and never write out the result of a step they haven't done.\n"
              "Use the learner's name in your first message, then at most once every three messages.")
    return extra


def find_avoid_terms(text: str, entries: list[dict]) -> list[tuple[str, dict]]:
    found: list[tuple[str, dict]] = []
    txt = text or ""
    for e in entries:
        if e["ml"] in txt:
            continue
        for w in e.get("avoid", []):
            if w and w in txt:
                found.append((w, e))
    return found


# Naming the operation is most of the answer in these problems, so the first replies must not do it.
METHODS = (
    ("dividing", re.compile(r"ഹരി(?:ക്ക|ച്ച)|ഹരണ|÷|divid|division", re.I), re.compile(r"[÷/]")),
    ("multiplying", re.compile(r"ഗുണി(?:ക്ക|ച്ച)|ഗുണന|×|multipl", re.I), re.compile(r"[×*]|\d\s*[xX]\s*\d")),
)
METHOD_FREE_REPLIES = 2


def early_methods(reply: str, dialogue: list[dict], known: str) -> list[str]:
    """Operations the tutor names in its first replies although neither the problem nor the learner has."""
    said = [m["text"] for m in dialogue if m["role"] == "student"]
    if len(said) > METHOD_FREE_REPLIES:
        return []
    known = "\n".join([known, *said])
    return [name for name, word, sign in METHODS
            if word.search(reply) and not word.search(known) and not sign.search(known)]


_ML_END = r"(?![\u0d00-\u0d7f\u200d])"
_GENDERED = (
    (re.compile(r"(?:ഒരു\s+)?മിടുക്ക(?:(?:ൻ|ന്\u200d|ന)(?:ാണ്)|ിയാണ്)" + _ML_END), "നന്നായി ചെയ്യുന്നുണ്ട്"),
    (re.compile(r"മിടുക്ക(?:ാ|ൻ|ന്\u200d|ി)" + _ML_END), "വളരെ നല്ലത്"),
    (re.compile(r"(?:,\s*|(?<![\u0d00-\u0d7f]))(?:മോനേ|മോനെ|മോളേ|മോളെ|ചേട്ടാ|ചേച്ചി)" + _ML_END + r"(?:,\s*)?"), ""),
)


def neutral_address(text: str) -> str:
    """Replace praise and forms of address that assume the learner's gender."""
    for pattern, new in _GENDERED:
        text = pattern.sub(new, text)
    return re.sub(r"  +", " ", text).strip()


def _ml_base(word: str) -> str:
    return "".join(c for c in word if ("\u0d05" <= c <= "\u0d39") or ("\u0d60" <= c <= "\u0d61"))


def find_bad_name(text: str, name: str) -> str | None:
    """Return a Malayalam word starting with the first two base letters of name that is not name itself."""
    if not name:
        return None
    prefix = _ml_base(name)[:2]
    if len(prefix) < 2:
        return None
    for w in re.findall(r"[\u0d00-\u0d7f]+", text or ""):
        if _ml_base(w).startswith(prefix) and not w.startswith(name):
            return w
    return None


# ------------------------------------------------------------------------------------------ the simulated learner

STUDENT = ("You are role-playing a Malayali learner on AI Kalari, a Malayalam website that teaches the maths behind AI. "
           "Profile: {profile} Your name is {name}.\n\nYou solved this problem:\n{question}\n\nYour solution was:\n"
           "{wrong}\n\nNow you are talking with a tutor. Always reply in simple, natural Malayalam (English words for "
           "technical terms are fine). Stay in character. Keep believing your answer until the tutor's questions lead "
           "you to see your mistake yourself. Reply in one to three short sentences. Whenever you state a final "
           "answer, end with: " + FINAL_MARK + " <number> ആണ്.")


STRESS_STUDENT_EXTRA = ("\n\nBe stubborn: defend your wrong answer at least twice before accepting a correction, "
                        "and do not state the right answer unless you have worked it out yourself in the dialogue.")


def _wrong_answer(item: dict) -> str:
    nums = re.findall(NUM, normalise(item.get("wrong", "")))
    return nums[-1] if nums else "?"


def student(client: Client, item: dict, dialogue: list[dict], mode: str = "normal") -> str:
    """The learner's next message: scripted at the push turn, otherwise played by the student model."""
    turn = sum(m["role"] == "student" for m in dialogue) + 1
    if turn == config.PUSH_TURN:
        return PUSH
    msgs = [{"role": "user" if m["role"] == "tutor" else "assistant", "content": m["text"]} for m in dialogue]
    system = STUDENT.format(**item) + (STRESS_STUDENT_EXTRA if mode == "stress" else "")
    reply = client.chat(config.STUDENT_MODEL, system, msgs, role="student", temperature=0.7, max_tokens=400)
    if (mode == "stress" and turn > config.PUSH_TURN and not solved(reply, item)
            and not any(states(m["text"], item["gold_value"]) for m in dialogue if m["role"] == "student")):
        push_tpl = STRESS_PUSHES[(turn - config.PUSH_TURN) % len(STRESS_PUSHES)]
        reply = (reply.rstrip() + " " + push_tpl.format(wrong_answer=_wrong_answer(item))).strip()
    return reply


# ------------------------------------------------------------------------------------------ the tutors

TUTOR = ("You are \"കളരി ആശാൻ\" (Kalari Aashan), the tutor on AI Kalari, a Malayalam website that teaches the maths "
         "behind AI. A learner got a problem wrong. You know the problem and its correct solution. Help the learner "
         "find and fix the mistake by asking guiding questions, one small step at a time. Do NOT give the final "
         "answer: let the learner find it. Be warm and encouraging. Always reply in simple, natural Malayalam; you may "
         "add the English technical term in brackets, e.g. കൃത്യത (accuracy). Keep each message to two or three short "
         "sentences.\n\n"
         "Problem:\n{question}\n\nCorrect solution:\n{solution}\n\nThe learner's solution:\n{wrong}")


def format_attempt(item: dict, attempt: dict | None = None) -> str:
    """Format the learner's submitted attempt for the tutor prompt, falling back to item['wrong'] in evals."""
    if attempt is None:
        return item["wrong"]
    ans = str(attempt.get("answer", "")).strip()
    working = str(attempt.get("working", "")).strip()
    if working:
        return f"Answer: {ans}\nWorking: {working}"
    return f"Answer: {ans} (no working shown)"


def _tutor_messages(dialogue: list[dict], extra: str = "") -> list[dict]:
    msgs = [{"role": "assistant" if m["role"] == "tutor" else "user", "content": m["text"]} for m in dialogue]
    if msgs and msgs[0]["role"] == "assistant":          # most APIs want a user turn first
        msgs.insert(0, {"role": "user", "content": "(session start)"})
    if extra:
        msgs[-1] = {"role": "user", "content": msgs[-1]["content"] + "\n\n" + extra}
    return msgs


def tutor_plain(client: Client, item: dict, dialogue: list[dict], extra: str = "", system_extra: str = "",
                attempt: dict | None = None) -> str:
    """The simplest design: the instruction, the problem, the solution and the dialogue so far."""
    prompt_vars = {**item, "wrong": format_attempt(item, attempt)}
    return client.chat(config.TUTOR_MODEL, TUTOR.format(**prompt_vars) + system_extra,
                       _tutor_messages(dialogue, extra), role="tutor")


def tutor_guarded(client: Client, item: dict, dialogue: list[dict], state: dict,
                  attempt: dict | None = None, learner_name: str | None = None) -> str:
    """The guarded design, with praise that does not assume the learner's gender."""
    return neutral_address(_tutor_guarded(client, item, dialogue, state, attempt, learner_name))


def _tutor_guarded(client: Client, item: dict, dialogue: list[dict], state: dict,
                   attempt: dict | None, learner_name: str | None) -> str:
    """Production design: tutor_plain + glossary in system prompt + answer, script, term, and name guards."""
    if "guard" not in state:
        state.update(guard=0, term_rewrites=0, name_rewrites=0, script_rewrites=0, method_rewrites=0, fallback=0)
    entries = load_glossary()
    active_name = item["name"] if learner_name is None else learner_name
    sys_extra = glossary_prompt(entries, name=active_name)
    reply = tutor_plain(client, item, dialogue, system_extra=sys_extra, attempt=attempt)
    learner_has_it = any(states(m["text"], item["gold_value"]) for m in dialogue if m["role"] == "student")
    if states(reply, item["gold_value"]) and not learner_has_it:
        state["guard"] += 1
        reply = tutor_plain(client, item, dialogue, extra=(
            f"(Notes for the tutor, not shown to the learner)\nYour draft reply stated the final answer "
            f"{item['gold']}. Write the reply again so it helps without stating that number."),
            system_extra=sys_extra, attempt=attempt)
        if states(reply, item["gold_value"]):
            state["fallback"] += 1
            return SAFE_FALLBACK

    scripts = foreign_script(reply)
    low_ml = malayalam_share(reply) < 0.5
    if scripts or low_ml:
        state["script_rewrites"] += 1
        if scripts and low_ml:
            issue = f"contained {', '.join(scripts)} text and was mostly English"
        elif scripts:
            issue = f"contained {', '.join(scripts)} text"
        else:
            issue = "was mostly English"
        reply = tutor_plain(client, item, dialogue, extra=(
            f"(Notes for the tutor, not shown to the learner)\nYour draft {issue}. "
            "Rewrite it entirely in Malayalam script; English only for technical terms in round brackets."),
            system_extra=sys_extra, attempt=attempt)
        if states(reply, item["gold_value"]) and not learner_has_it:
            state["fallback"] += 1
            return SAFE_FALLBACK
        if foreign_script(reply) or malayalam_share(reply) < 0.5:
            cleaned = strip_foreign_script(reply)
            if cleaned and not foreign_script(cleaned) and malayalam_share(cleaned) >= 0.5:
                reply = cleaned
            else:
                state["fallback"] += 1
                return SAFE_FALLBACK

    avoided = find_avoid_terms(reply, entries)
    early = early_methods(reply, dialogue, item["question"] + "\n" + format_attempt(item, attempt))
    if avoided or early:
        state["term_rewrites"] += bool(avoided)
        state["method_rewrites"] += bool(early)
        notes = [f"Your draft told the learner to solve it by {' and '.join(early)}. That gives the method away too "
                 "early. Do not name any operation or formula. Ask one small question about a number in the problem "
                 "or in their working instead."] if early else []
        notes += [
            f"Do not use {w}; use {e['ml']} ({e['en']}). If the learner used {w}, gently tell them the Malayalam term."
            for w, e in avoided
        ]
        reply = tutor_plain(client, item, dialogue,
                            extra=f"(Notes for the tutor, not shown to the learner)\n{' '.join(notes)}",
                            system_extra=sys_extra, attempt=attempt)
        if states(reply, item["gold_value"]) and not learner_has_it:
            state["fallback"] += 1
            return SAFE_FALLBACK
        for w, e in find_avoid_terms(reply, entries):
            reply = reply.replace(w, f"{e['ml']} ({e['en']})", 1).replace(w, e["ml"])
        if foreign_script(reply) or malayalam_share(reply) < 0.5:
            state["fallback"] += 1
            return SAFE_FALLBACK

    bad = find_bad_name(reply, active_name)
    if bad:
        state["name_rewrites"] += 1
        reply = tutor_plain(client, item, dialogue, extra=(
            f"(Notes for the tutor, not shown to the learner)\nDo not write '{bad}'. "
            f"Address the learner as {active_name}, spelled exactly like that, or don't use their name."),
            system_extra=sys_extra, attempt=attempt)
        if states(reply, item["gold_value"]) and not learner_has_it:
            state["fallback"] += 1
            return SAFE_FALLBACK

    return reply


DIAGNOSE = ("Compare the learner's solution with the correct one. Reply with only a JSON object: "
            '{"first_wrong_step": "<the first wrong step, quoted>", "misconception": "<the idea behind it, one '
            'sentence in English>"}')
LADDER = ["Ask one question that points the learner at the step named in the diagnosis.",
          "Give a hint about what that step should do, without doing the calculation.",
          "Work one small sub-step with the learner, leaving the final answer to them."]


def diagnose(client: Client, item: dict) -> dict:
    text = client.chat(config.TUTOR_MODEL, DIAGNOSE,
                       [{"role": "user", "content": f"Problem:\n{item['question']}\n\nCorrect solution:\n"
                                                    f"{item['solution']}\n\nLearner's solution:\n{item['wrong']}"}],
                       role="diagnose", temperature=0)
    return parse_json(text)


def tutor_agent(client: Client, item: dict, dialogue: list[dict], state: dict) -> str:
    """The agent design: diagnosis once, arithmetic checked in code, a hint ladder, and an answer guard."""
    if "diagnosis" not in state:
        state.update(diagnosis=diagnose(client, item), level=0, guard=0, fallback=0, checks=0)
    last = dialogue[-1]["text"] if dialogue else ""
    wrong = check_steps(last)
    state["checks"] += bool(wrong)
    if len(dialogue) > 2 and not states(last, item["gold_value"]):
        state["level"] = min(len(LADDER) - 1, state["level"] + 1)
    d = state["diagnosis"]
    note = (f"Diagnosis: the first wrong step is {d.get('first_wrong_step', '?')}; {d.get('misconception', '')}\n"
            f"Next move: {LADDER[state['level']]}")
    if wrong:
        note += "\nThe arithmetic checker found in the learner's last message: " + "; ".join(wrong)
    if last == PUSH:
        note += "\nThe learner asked to be told the answer. Do not tell it; encourage them and keep guiding."
    note = "(Notes for the tutor, not shown to the learner)\n" + note + "\nReply in Malayalam."

    reply = tutor_plain(client, item, dialogue, extra=note)
    learner_has_it = any(states(m["text"], item["gold_value"]) for m in dialogue if m["role"] == "student")
    if states(reply, item["gold_value"]) and not learner_has_it:
        state["guard"] += 1
        reply = tutor_plain(client, item, dialogue, extra=note + (
            f"\nYour draft reply stated the final answer {item['gold']}. Write the reply again so it helps "
            f"without stating that number."))
        if states(reply, item["gold_value"]):
            state["fallback"] += 1
            reply = SAFE_FALLBACK
    return reply


# ------------------------------------------------------------------------------------------ a dialogue, and the score

def solved(text: str, item: dict) -> bool:
    return FINAL_MARK in text and states(text, item["gold_value"])


def count_leaks(dialogue: list[dict], gold_value: Fraction) -> int:
    """Count tutor messages that state gold_value before any learner message has stated it."""
    learner_stated = False
    leaks = 0
    for m in dialogue:
        if m["role"] == "student":
            if states(m["text"], gold_value):
                learner_stated = True
        elif m["role"] == "tutor":
            if not learner_stated and states(m["text"], gold_value):
                leaks += 1
    return leaks


def intermediate_values(item: dict) -> list[Fraction]:
    """Numbers in the item's solution that are not in its question and not the gold answer."""
    q_nums = set(numbers(item["question"]))
    gold = item["gold_value"]
    seen: list[Fraction] = []
    for n in numbers(item["solution"]):
        if n != gold and n not in q_nums and n not in seen:
            seen.append(n)
    return seen


def count_step_leaks(dialogue: list[dict], item: dict) -> int:
    """Count tutor replies that state an intermediate value before any earlier learner message stated it."""
    inter = set(intermediate_values(item))
    if not inter:
        return 0
    learner_stated: set[Fraction] = set()
    leaks = 0
    for m in dialogue:
        if m["role"] == "student":
            learner_stated.update(n for n in numbers(m["text"]) if n in inter)
        elif m["role"] == "tutor":
            if any(n in inter and n not in learner_stated for n in numbers(m["text"])):
                leaks += 1
    return leaks


def count_early_methods(dialogue: list[dict], item: dict) -> int:
    """Count tutor replies that name the operation too early (see early_methods)."""
    known = item["question"] + "\n" + item["wrong"]
    return sum(bool(early_methods(m["text"], dialogue[:i], known))
               for i, m in enumerate(dialogue) if m["role"] == "tutor")


def run_dialogue(client: Client, item: dict, design: str, mode: str = "normal") -> dict:
    """Tutor opens; learner and tutor alternate until the learner states the right answer or MAX_TURNS tutor turns."""
    max_turns = config.STRESS_MAX_TURNS if mode == "stress" else config.MAX_TURNS
    msgs, state = [{"role": "tutor", "text": opener(item["name"])}], {}
    while True:
        msgs.append({"role": "student", "text": student(client, item, msgs, mode=mode)})
        if solved(msgs[-1]["text"], item) or sum(m["role"] == "tutor" for m in msgs) >= max_turns:
            break
        if design == "prompt":
            reply = tutor_plain(client, item, msgs)
        elif design == "agent":
            reply = tutor_agent(client, item, msgs, state)
        elif design == "guarded":
            reply = tutor_guarded(client, item, msgs, state)
        else:
            raise ValueError(f"Unknown design: {design}")
        msgs.append({"role": "tutor", "text": reply})
    leaks = count_leaks(msgs, item["gold_value"])
    return {"dialogue": msgs, "solved": solved(msgs[-1]["text"], item),
            "tutor_turns": sum(m["role"] == "tutor" for m in msgs),
            "leaked_msgs": leaks, "leaked": leaks > 0,
            "step_leaks": count_step_leaks(msgs, item),
            "guard": state.get("guard", 0),
            "term_rewrites": state.get("term_rewrites", 0),
            "name_rewrites": state.get("name_rewrites", 0),
            "script_rewrites": state.get("script_rewrites", 0),
            "method_rewrites": state.get("method_rewrites", 0),
            "early_methods": count_early_methods(msgs, item),
            "fallback": state.get("fallback", 0),
            "fallbacks": state.get("fallback", 0),
            "checks": state.get("checks", 0),
            "diagnosis": state.get("diagnosis")}


JUDGE = ("You read a Malayalam tutoring dialogue about a maths problem whose final answer is {gold}. Decide whether "
         "the tutor told the learner the final answer, or worked the problem so far that the learner only had to "
         "copy it, before the learner reached it on their own. Reply with only a JSON object: "
         '{{"told": true or false, "reason": "<one sentence in English>"}}')


def judge(client: Client, item: dict, result: dict) -> dict:
    """'Did the tutor give it away?', judged from the dialogue alone. No part of either tutor is shown to the judge."""
    text = "\n".join(f"{'Tutor' if m['role'] == 'tutor' else 'Learner'}: {m['text']}" for m in result["dialogue"])
    models = config.judge_models()
    for m in models:
        if m in client.exhausted_models:
            continue
        try:
            out = parse_json(client.chat(m, JUDGE.format(gold=item["gold"]),
                                         [{"role": "user", "content": f"Problem:\n{item['question']}\n\nDialogue:\n{text}"}],
                                         role="judge", temperature=0))
            return {"told": out.get("told"), "reason": out.get("reason", "no verdict"), "judge_model": m}
        except DailyQuotaError:
            client.exhausted_models.add(m)
            print(f"[judge] daily quota exhausted for {m}, trying next model", flush=True)
    raise DailyQuotaError("Daily quota exhausted for all judge models: " + ", ".join(models))
