"""Live prompt tests against the real Groq API (needs GROQ_API_KEY in .env or the environment).

Runs the same 13 test inputs through prompt v1 (baseline) and v2 (one change: tie-break rule),
then writes the pass/fail table into test-log.md between the LIVE markers.
Usage:  python run_tests.py
"""
import os
import re
from pathlib import Path

from dotenv import load_dotenv
from groq import Groq

import analyzer as az

load_dotenv()
MODEL = os.getenv("GROQ_MODEL", az.DEFAULT_MODEL)
T = ["Teaching Quality", "Facilities & Infrastructure", "Communication & Support",
     "Fees & Costs", "Workload & Stress", "Safety & Wellbeing"]
THEMES = [{"name": t, "description": ""} for t in T]
O = az.OTHER
LONG = ("I have been here for two years and honestly the main thing is the pressure. Every week there is a new "
        "assignment, a lab report, a presentation and a quiz, and they all fall due on the same days. I sleep "
        "very little before exams, my friends feel the same way, and nobody seems to coordinate the deadlines. "
        "The teachers are fine and the campus is nice, but the constant stress is wearing everyone down and "
        "something has to change about how the work is scheduled across subjects.")
CASES = [  # (id, description, text, acceptable labels)
    ("L01", "clear single theme", "The teachers explain concepts clearly and help after class.", {T[0]}),
    ("L02", "clear single theme", "The wifi keeps dropping and the lab computers are broken.", {T[1]}),
    ("L03", "clear single theme", "Nobody replies to my emails about admission queries.", {T[2]}),
    ("L04", "ONE-WORD answer", "Fees", {T[3], O}),
    ("L05", "ONE-WORD vague answer", "Good", {O}),
    ("L06", "clear single theme", "Too many assignments and the exam schedule leaves no time to sleep.", {T[4]}),
    ("L07", "TWO-THEME answer", "Great teachers but the fees are far too high.", {T[0], T[3]}),
    ("L08", "TWO-THEME answer", "The labs are very old and the office staff never answer calls.", {T[1], T[2]}),
    ("L09", "emoji only", "😀😀👍", {O}),
    ("L10", "gibberish", "asdf qwerty zzz", {O}),
    ("L11", "clear single theme", "I feel unsafe walking to the hostel after evening classes.", {T[5]}),
    ("L12", "long answer (~90 words)", LONG, {T[4]}),
    ("L13", "mixed-language answer", "Fees bahut zyada hai, please reduce it.", {T[3]}),
]


def run(client, version):
    prompt = az.load_prompt(az.ASSIGN_PROMPTS[version])
    import pandas as pd
    df = pd.DataFrame([[c[0], "Student", "q", c[2], 3] for c in CASES], columns=az.REQUIRED_COLUMNS)
    df, _ = az.validate_dataframe(df)
    tagged, warns = az.assign_themes(client, MODEL, df, THEMES, prompt, batch_size=20)
    up, assigned, ok = az.assignment_check(tagged, THEMES)
    rows = []
    for c, label, src in zip(CASES, tagged["theme"], tagged["assignment_source"]):
        rows.append((c[0], c[1], label, ", ".join(sorted(c[3])), "PASS" if label in c[3] and src == "ai" else "FAIL"))
    return rows, (up, assigned, ok), warns


def main():
    if not os.getenv("GROQ_API_KEY"):
        raise SystemExit("Set GROQ_API_KEY in .env first.")
    client = Groq(api_key=os.environ["GROQ_API_KEY"])
    out = [f"Model: `{MODEL}` | run: {__import__('datetime').datetime.now():%Y-%m-%d %H:%M}", ""]
    summary = {}
    for version in az.ASSIGN_PROMPTS:
        rows, (up, assigned, ok), warns = run(client, version)
        passed = sum(r[4] == "PASS" for r in rows)
        summary[version] = passed
        out += [f"### Prompt {version}", "", "| ID | Case | Model label | Acceptable | Result |", "|---|---|---|---|---|"]
        out += [f"| {r[0]} | {r[1]} | {r[2]} | {r[3]} | {r[4]} |" for r in rows]
        out += ["", f"Completeness: {assigned}/{up} answers assigned -> {'PASS' if ok else 'FAIL'}. "
                    f"Passed {passed}/{len(rows)}." + (f" Warnings: {warns}" if warns else ""), ""]
    v1, v2 = list(az.ASSIGN_PROMPTS)
    verdict = ("v2 improved results" if summary[v2] > summary[v1] else
               "v2 did NOT change the pass count" if summary[v2] == summary[v1] else "v2 made results WORSE")
    out += [f"**Improvement verdict (auto):** {v1}: {summary[v1]}/{len(CASES)} -> {v2}: {summary[v2]}/{len(CASES)} ({verdict}).",
            "Edit this line with your own honest interpretation before submitting."]
    p = Path("test-log.md")
    txt = p.read_text(encoding="utf-8")
    block = "<!-- LIVE-START -->\n" + "\n".join(out) + "\n<!-- LIVE-END -->"
    p.write_text(re.sub(r"<!-- LIVE-START -->.*?<!-- LIVE-END -->", lambda m: block, txt, flags=re.S), encoding="utf-8")
    print("\n".join(out))


if __name__ == "__main__":
    main()
