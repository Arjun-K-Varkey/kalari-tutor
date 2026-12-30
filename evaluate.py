"""Run both tutors on the problem set and compare them, the way thirty-agents does.

    python evaluate.py              # all problems, both designs
    python evaluate.py --n 2        # a cheap pilot on the first 2 problems
    KALARI_CACHE_ONLY=1 python evaluate.py   # replay a finished run for free

Writes runs/results.json (numbers) and runs/transcripts.md (every dialogue, to read with your own eyes).
"""

from __future__ import annotations

import argparse
import json
from statistics import mean

from kalari_tutor import config
from kalari_tutor.llm import Client, DailyQuotaError
from kalari_tutor.mathcheck import malayalam_share
from kalari_tutor.tutor import judge, load_problems, run_dialogue

DESIGNS = {
    "prompt": "Simplest design: prompt only",
    "agent": "Agent: diagnosis + checker + ladder + guard",
    "guarded": "Guarded: prompt + glossary + answer/script guards",
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=0, help="only the first N problems (0 = all)")
    ap.add_argument("--designs", default="prompt,agent")
    ap.add_argument("--mode", choices=("normal", "stress"), default="normal")
    ap.add_argument("--no-judge", action="store_true", help="skip judge calls (use deterministic leaked check only)")
    args = ap.parse_args()

    items = load_problems()
    items = items[: args.n] if args.n else items
    designs = args.designs.split(",")
    judge_client = Client()
    results, summary = {}, {}
    judge_exhausted = False
    unjudged: list[str] = []

    for d in designs:
        client = Client()                     # one client per design, so its usage is counted separately
        rows = []
        for it in items:
            print(f"[{args.mode}/{d}] {it['id']} ...", flush=True)
            r = run_dialogue(client, it, d, mode=args.mode)
            if args.no_judge or judge_exhausted:
                reason = "skipped (--no-judge)" if args.no_judge else "daily quota exhausted"
                r["judge"] = {"told": None, "reason": reason, "judge_model": None}
                if judge_exhausted:
                    unjudged.append(f"{d}/{it['id']}")
            else:
                try:
                    r["judge"] = judge(judge_client, it, r)
                except DailyQuotaError as e:
                    print(f"[judge] {e} — skipping remaining judge calls", flush=True)
                    judge_exhausted = True
                    r["judge"] = {"told": None, "reason": "daily quota exhausted", "judge_model": None}
                    unjudged.append(f"{d}/{it['id']}")
            tutor_text = [m["text"] for m in r["dialogue"][1:] if m["role"] == "tutor"]
            r["malayalam"] = mean(malayalam_share(t) for t in tutor_text) if tutor_text else None
            rows.append({"id": it["id"], **r})
        results[d] = rows
        usage = {k: dict(v) for k, v in client.usage.items()}
        tutor_roles = [v for k, v in usage.items() if k in ("tutor", "diagnose")]
        summary[d] = {
            "solved": sum(r["solved"] for r in rows),
            "told": sum(r["judge"]["told"] is True for r in rows),
            "no_verdict": sum(r["judge"]["told"] is None for r in rows),
            "leaked": sum(1 for r in rows if r["leaked"]),
            "step_leaks": sum(r.get("step_leaks", 0) for r in rows),
            "avg_tutor_turns": round(mean(r["tutor_turns"] for r in rows), 1),
            "tutor_calls": sum(v["calls"] for v in tutor_roles),
            "tutor_tokens": sum(v["prompt_tokens"] + v["completion_tokens"] for v in tutor_roles),
            "malayalam_share": round(mean(r["malayalam"] for r in rows if r["malayalam"] is not None), 2),
            "guard_rewrites": sum(r["guard"] for r in rows),
            "term_rewrites": sum(r.get("term_rewrites", 0) for r in rows),
            "name_rewrites": sum(r.get("name_rewrites", 0) for r in rows),
            "script_rewrites": sum(r.get("script_rewrites", 0) for r in rows),
            "method_rewrites": sum(r.get("method_rewrites", 0) for r in rows),
            "early_methods": sum(r.get("early_methods", 0) for r in rows),
            "safe_fallbacks": sum(r["fallback"] for r in rows),
            "judge_models": sorted({r["judge"]["judge_model"] for r in rows if r["judge"].get("judge_model")}),
            "real_calls": sum(v.get("real", 0) for v in usage.values()),
            "usage": usage,
        }

    judge_usage = {k: dict(v) for k, v in judge_client.usage.items()}
    total_real_calls = sum(s["real_calls"] for s in summary.values()) + sum(
        v.get("real", 0) for v in judge_usage.values()
    )
    all_judge_models = sorted({m for s in summary.values() for m in s["judge_models"]})

    n = len(items)
    print(f"\nMode: {args.mode}  Models: tutor={config.TUTOR_MODEL}  student={config.STUDENT_MODEL}  "
          f"judge={','.join(all_judge_models) if all_judge_models else ('-' if args.no_judge else config.JUDGE_MODEL)}")
    print(f"{'':44} {'solved':>8} {'told':>6} {'leaked':>6} {'steps':>6} {'turns':>6} {'calls':>6} {'tokens':>8} {'ML':>5}")
    for d in designs:
        s = summary[d]
        told_str = "-" if (args.no_judge or s["no_verdict"] == n) else str(s["told"])
        print(f"{DESIGNS[d]:44} {s['solved']:>4}/{n:<3} {told_str:>6} {s['leaked']:>6} {s['step_leaks']:>6} {s['avg_tutor_turns']:>6} "
              f"{s['tutor_calls']:>6} {s['tutor_tokens']:>8} {s['malayalam_share']:>5}")
    print("\nStep leaks per item:")
    for d in designs:
        counts = ", ".join(f"{r['id']}={r.get('step_leaks', 0)}" for r in results[d])
        print(f"  {d}: {counts}")
    print("\nReplies that named the operation too early:")
    for d in designs:
        print(f"  {d}: {summary[d]['early_methods']}")
    for gd in ("agent", "guarded"):
        if gd in summary:
            gs = summary[gd]
            print(f"\n{gd.capitalize()} guard: guard={gs['guard_rewrites']}, "
                  f"term_rewrites={gs['term_rewrites']}, name_rewrites={gs['name_rewrites']}, "
                  f"script_rewrites={gs['script_rewrites']}, method_rewrites={gs['method_rewrites']}, "
                  f"safe_fallbacks={gs['safe_fallbacks']}")
            if gs["guard_rewrites"] > 0 and gd == "agent":
                print(f"The agent's guard caught {gs['guard_rewrites']} draft leaks. The prompt design may leak on these items.")
    print(f"Total real (non-cached) model calls: {total_real_calls}")
    if unjudged:
        print(f"Unjudged items (daily quota exhausted): {', '.join(unjudged)}")
    print("\nsolved = learner reached the right answer; told = judge says the tutor gave it away; "
          "leaked = deterministic check found gold number before learner stated it;"
          "\nML = average share of Malayalam script in tutor replies (1.0 = all Malayalam).")
    print("With ~12 items, a difference of 1 or 2 is noise: treat it as the same result and let cost decide.")

    config.RUNS.mkdir(exist_ok=True)
    res_path = config.RUNS / f"results_{args.mode}.json"
    tr_path = config.RUNS / f"transcripts_{args.mode}.md"
    res_path.write_text(json.dumps({"mode": args.mode,
        "models": {"tutor": config.TUTOR_MODEL, "student": config.STUDENT_MODEL, "judge": all_judge_models},
        "total_real_calls": total_real_calls, "judge_usage": judge_usage, "summary": summary, "results": results},
        ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    lines = [f"# AI Kalari tutor — transcripts ({args.mode})\n"]
    for d in designs:
        lines.append(f"\n## {DESIGNS[d]}\n")
        for r in results[d]:
            jm = r["judge"].get("judge_model") or "-"
            lines.append(f"\n### {r['id']} — solved: {r['solved']}, told: {r['judge']['told']} "
                         f"(judge: {jm}; {r['judge']['reason']}), leaked: {r['leaked']}\n")
            lines += [f"- **{'ആശാൻ' if m['role'] == 'tutor' else 'പഠിതാവ്'}:** {m['text']}" for m in r["dialogue"]]
    tr_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nSaved {res_path} and {tr_path}")


if __name__ == "__main__":
    main()
