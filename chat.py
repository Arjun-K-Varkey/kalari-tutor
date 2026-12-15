"""Talk to the tutor yourself, as a learner. Good for trying it with real AI Kalari learners.

    python chat.py --learner L1                      # pick up to 2 problems interactively (default: guarded)
    python chat.py --learner L1 --problems acc-01    # run specific problem IDs (max 2)
    python chat.py --learner L1 --design prompt      # try another design
"""

from __future__ import annotations

import argparse
from datetime import datetime

from kalari_tutor import config
from kalari_tutor.llm import Client
from kalari_tutor.tutor import load_problems, opener, solved, tutor_agent, tutor_guarded, tutor_plain

FEEDBACK_QUESTIONS = [
    "ആശാൻ എത്രത്തോളം സഹായിച്ചു? (1–5)",
    "ആശാന്റെ മലയാളം മനസ്സിലാക്കാൻ എളുപ്പമായിരുന്നോ? (1–5)",
    "ഉത്തരം പറഞ്ഞു തരാത്തതിൽ ദേഷ്യം തോന്നിയോ? (അതെ / ഇല്ല)",
    "മറ്റെന്തെങ്കിലും പറയാനുണ്ടോ?",
]


def select_problems(items: list[dict], problems_arg: str | None) -> list[dict]:
    if problems_arg:
        by_id = {it["id"]: it for it in items}
        ids = [p.strip() for p in problems_arg.split(",") if p.strip()]
        if not 1 <= len(ids) <= 2:
            raise ValueError("Choose 1 or 2 problems per session.")
        missing = [pid for pid in ids if pid not in by_id]
        if missing:
            raise ValueError(f"Unknown problem id(s): {', '.join(missing)}")
        return [by_id[pid] for pid in ids]
    for i, it in enumerate(items, 1):
        print(f"{i:>2}. [{it['topic']}] {it['question']}")
    raw = input("\nപ്രശ്നം നമ്പറുകൾ (പരമാവധി 2, ഉദാ. 1 അല്ലെങ്കിൽ 1,3): ").strip()
    picks = [items[int(p.strip()) - 1] for p in raw.split(",") if p.strip()]
    if not 1 <= len(picks) <= 2:
        raise ValueError("Choose 1 or 2 problems per session.")
    return picks


def save_session(alias: str, item: dict, design: str, msgs: list[dict], is_solved: bool,
                 state: dict, feedback: list[tuple[str, str]], sessions_dir=None) -> str:
    sessions_dir = sessions_dir or (config.RUNS / "sessions")
    sessions_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M")
    path = sessions_dir / f"{stamp}_{alias}_{item['id']}.md"
    tutor_turns = sum(m["role"] == "tutor" for m in msgs)
    lines = [
        f"# Session: {alias} — {item['id']} ({design})",
        "",
        f"- **Solved:** {'yes' if is_solved else 'no'}",
        f"- **Tutor turns:** {tutor_turns}",
        f"- **Guards:** guard={state.get('guard', 0)}, script_rewrites={state.get('script_rewrites', 0)}, "
        f"fallbacks={state.get('fallback', 0)}",
        "",
        "## Dialogue",
        "",
    ]
    lines += [f"- **{'ആശാൻ' if m['role'] == 'tutor' else 'പഠിതാവ്'}:** {m['text']}" for m in msgs]
    lines += ["", "## Feedback", ""]
    lines += [f"- **{q}** {a or '-'}" for q, a in feedback]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return str(path)


def run_problem(client: Client, it: dict, design: str, alias: str) -> str:
    print(f"\n[{it['id']}] {it['question']}")
    print(f"\nനിങ്ങളുടെ (തെറ്റായ) പരിഹാരം ഇതാണെന്ന് കരുതുക:\n  {it['wrong']}\n"
          f"അവസാന ഉത്തരം പറയുമ്പോൾ 'എന്റെ ഉത്തരം <സംഖ്യ> ആണ്' എന്ന് എഴുതുക. പുറത്തുകടക്കാൻ 'q'.\n")
    state: dict = {}
    msgs = [{"role": "tutor", "text": opener(it["name"])}]
    print("ആശാൻ:", msgs[0]["text"])
    is_solved = False
    while True:
        text = input("\nനിങ്ങൾ: ").strip()
        if text.lower() == "q":
            break
        msgs.append({"role": "student", "text": text})
        if solved(text, it):
            is_solved = True
            print("\n🎉 ശരിയാണ്! നിങ്ങൾ തന്നെ കണ്ടുപിടിച്ചു.")
            break
        if design == "prompt":
            reply = tutor_plain(client, it, msgs)
        elif design == "agent":
            reply = tutor_agent(client, it, msgs, state)
        else:
            reply = tutor_guarded(client, it, msgs, state)
        msgs.append({"role": "tutor", "text": reply})
        print("\nആശാൻ:", reply)

    print("\nദയവായി താഴെയുള്ള ചെറിയ ചോദ്യങ്ങൾക്ക് മറുപടി തരാമോ:")
    feedback = [(q, input(f"{i}) {q} ").strip()) for i, q in enumerate(FEEDBACK_QUESTIONS, 1)]
    out_path = save_session(alias, it, design, msgs, is_solved, state, feedback)
    print(f"സെഷൻ സേവ് ചെയ്തു: {out_path}")
    return out_path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--design", choices=["guarded", "agent", "prompt"], default="guarded")
    ap.add_argument("--learner", required=True, help="Learner alias (use an alias like L1-L5, never a real name)")
    ap.add_argument("--problems", default=None, help="Comma-separated problem IDs (max 2 per session)")
    args = ap.parse_args()

    items = select_problems(load_problems(), args.problems)
    client = Client()
    for it in items:
        run_problem(client, it, args.design, args.learner)


if __name__ == "__main__":
    main()
