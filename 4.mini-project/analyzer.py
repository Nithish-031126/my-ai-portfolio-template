"""Core logic for the Survey Response Theme Analyzer.

No Streamlit imports here so the logic can be unit-tested offline.
All counts, totals, averages and filters are computed with pandas;
the LLM only proposes themes, labels answers and writes narrative text.
"""
from __future__ import annotations

import json
import re
import time
from pathlib import Path

import pandas as pd

REQUIRED_COLUMNS = ["response_id", "respondent_group", "question", "answer", "satisfaction"]
OTHER = "Other"
DEFAULT_MODEL = "openai/gpt-oss-20b"
PROMPT_DIR = Path(__file__).parent / "prompts"
ASSIGN_PROMPTS = {
    "v1 (baseline)": "02_assign_themes_v1.txt",
    "v2 (tie-break rule)": "02_assign_themes_v2.txt",
}
SLEEP = time.sleep  # patched in tests
FATAL_ERRORS = {"AuthenticationError", "PermissionDeniedError", "NotFoundError", "BadRequestError"}


class AnalyzerError(Exception):
    """User-facing error. fatal=True means retrying is pointless (e.g. bad API key)."""

    def __init__(self, message: str, fatal: bool = False):
        super().__init__(message)
        self.fatal = fatal


# ----------------------------------------------------------------- prompts
def load_prompt(filename: str) -> str:
    path = PROMPT_DIR / filename
    if not path.exists():
        raise AnalyzerError(f"Prompt file not found: prompts/{filename}", fatal=True)
    return path.read_text(encoding="utf-8").strip()


# ----------------------------------------------------------- data handling
def read_csv(file_or_path) -> pd.DataFrame:
    try:
        return pd.read_csv(file_or_path)
    except pd.errors.EmptyDataError:
        raise AnalyzerError("The uploaded file is empty. Please upload a CSV with a header row and data.")
    except UnicodeDecodeError:
        try:
            if hasattr(file_or_path, "seek"):
                file_or_path.seek(0)
            return pd.read_csv(file_or_path, encoding="latin-1")
        except Exception:
            raise AnalyzerError("Could not read the file's text encoding. Save it as UTF-8 CSV and try again.")
    except pd.errors.ParserError as e:
        raise AnalyzerError(f"The file is not a valid CSV: {e}")


_EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
_URL = re.compile(r"(?:https?://|www\.)\S+", re.I)
_PHONE = re.compile(r"(?<!\w)(?:\+?\d{1,3}[\s-]?)?(?:\(?\d{2,5}\)?[\s-]?){2,4}\d{2,4}(?!\w)")
_TITLE_NAME = re.compile(r"\b(?:Mr|Mrs|Ms|Miss|Dr|Prof)\.?\s+[A-Z][a-z]+(?:\s+[A-Z][a-z]+)?")
_MY_NAME = re.compile(r"\b(my name is|i am called|i'm called)\s+[A-Z][a-z]+(?:\s+[A-Z][a-z]+)?", re.I)
_ID_NUM = re.compile(r"\b(?:roll|reg(?:istration)?|student|staff|employee|id)\s*(?:no\.?|number|#)?\s*[:\-]?\s*[A-Za-z]*\d[\w-]*", re.I)


def redact(text: str) -> str:
    """Remove obvious identifying details (emails, phones, URLs, names, ID numbers)."""
    if not isinstance(text, str):
        return ""
    t = _EMAIL.sub("[EMAIL]", text)
    t = _URL.sub("[URL]", t)
    t = _MY_NAME.sub(lambda m: f"{m.group(1)} [NAME]", t)
    t = _TITLE_NAME.sub("[NAME]", t)
    t = _ID_NUM.sub("[ID]", t)
    t = _PHONE.sub(lambda m: "[PHONE]" if len(re.sub(r"\D", "", m.group())) >= 8 else m.group(), t)
    return t.strip()


def validate_dataframe(df: pd.DataFrame):
    """Return (clean_df, warnings). Raise AnalyzerError for a wrong or empty file."""
    warnings: list[str] = []
    if df is None or df.empty:
        raise AnalyzerError("The file has no data rows. Please upload a CSV with at least one response.")
    df = df.copy()
    df.columns = [str(c).strip().lower() for c in df.columns]
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise AnalyzerError(
            f"Missing required column(s): {', '.join(missing)}. "
            f"Expected columns: {', '.join(REQUIRED_COLUMNS)}."
        )
    df = df[REQUIRED_COLUMNS].copy()
    df["response_id"] = df["response_id"].astype(str).str.strip()
    dups = int(df["response_id"].duplicated().sum())
    if dups:
        raise AnalyzerError(f"response_id must be unique, but {dups} duplicate id(s) were found.")
    df["respondent_group"] = df["respondent_group"].fillna("Unknown").astype(str).str.strip().str.title()
    df["question"] = df["question"].fillna("").astype(str).str.strip()
    df["answer"] = df["answer"].fillna("").astype(str).str.strip()
    df["satisfaction"] = pd.to_numeric(df["satisfaction"], errors="coerce")
    bad = ~df["satisfaction"].between(1, 5)
    if bad.any():
        warnings.append(f"{int(bad.sum())} row(s) have a missing or out-of-range satisfaction score (not 1-5); "
                        "they are ignored in averages.")
        df.loc[bad, "satisfaction"] = float("nan")
    blank = int(df["answer"].eq("").sum())
    if blank:
        warnings.append(f"{blank} row(s) have a blank answer; they are labelled 'Other' without calling the AI.")
    df["answer_clean"] = df["answer"].map(redact)
    return df.reset_index(drop=True), warnings


def satisfaction_by_group(df: pd.DataFrame) -> pd.DataFrame:
    out = (df.groupby("respondent_group")["satisfaction"]
             .agg(responses="size", avg_satisfaction="mean").round(2).reset_index())
    return out


# --------------------------------------------------------------- LLM calls
def parse_json(text: str):
    if not isinstance(text, str) or not text.strip():
        raise AnalyzerError("The model returned an empty response.")
    t = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.M).strip()
    try:
        return json.loads(t)
    except json.JSONDecodeError:
        s, e = t.find("{"), t.rfind("}")
        if s != -1 and e > s:
            try:
                return json.loads(t[s:e + 1])
            except json.JSONDecodeError:
                pass
    raise AnalyzerError("The model returned invalid JSON.")


def call_llm_json(client, model: str, system_prompt: str, payload: dict,
                  max_tokens: int = 2000, retries: int = 2):
    """Call Groq chat completions in JSON mode with retries and clear errors."""
    last = "unknown error"
    for attempt in range(retries + 1):
        try:
            resp = client.chat.completions.create(
                model=model, temperature=0, max_tokens=max_tokens,
                response_format={"type": "json_object"},
                messages=[{"role": "system", "content": system_prompt},
                          {"role": "user", "content": json.dumps(payload, ensure_ascii=False)}],
            )
            content = resp.choices[0].message.content
        except Exception as e:  # noqa: BLE001 - classify by class name (no hard groq import)
            name = type(e).__name__
            if name in FATAL_ERRORS:
                hint = {"AuthenticationError": "Invalid GROQ_API_KEY - check your secrets / .env file.",
                        "PermissionDeniedError": "The API key is not allowed to use this model.",
                        "NotFoundError": f"Model '{model}' was not found. Pick another model name in the sidebar.",
                        "BadRequestError": f"The API rejected the request: {e}"}[name]
                raise AnalyzerError(hint, fatal=True) from e
            last = f"{name}: {e}"
            if attempt < retries:
                SLEEP(2 * (attempt + 1) * (2 if name == "RateLimitError" else 1))
            continue
        try:
            return parse_json(content)
        except AnalyzerError as e:
            last = str(e)
    raise AnalyzerError(f"The AI did not return usable output after {retries + 1} attempts ({last}).")


# ------------------------------------------------------------------ themes
def sample_answers(df: pd.DataFrame, n: int = 60, seed: int = 42) -> list[str]:
    s = df.loc[df["answer_clean"].str.strip().ne(""), "answer_clean"]
    if s.empty:
        raise AnalyzerError("There are no non-empty answers to analyse.")
    s = s.sample(min(n, len(s)), random_state=seed)
    return [t[:300] for t in s]


def clean_themes(themes) -> list[dict]:
    """Validate an approved theme list: 5-8 unique, non-empty names, no 'Other'."""
    out, seen = [], set()
    for t in themes:
        name = str(t.get("name", "") if isinstance(t, dict) else "").strip()
        desc = str(t.get("description", "") if isinstance(t, dict) else "").strip()
        if not name or name.lower() == OTHER.lower() or name.lower() in seen or name.lower() == "nan":
            continue
        seen.add(name.lower())
        out.append({"name": name, "description": desc})
    if len(out) < 5:
        raise AnalyzerError(f"Need 5-8 themes but only {len(out)} valid theme(s) are available.")
    if len(out) > 8:
        raise AnalyzerError(f"Need 5-8 themes but {len(out)} were given. Delete some rows.")
    return out


def propose_themes(client, model: str, answers: list[str], system_prompt: str) -> list[dict]:
    data = call_llm_json(client, model, system_prompt, {"answers": answers}, max_tokens=1200)
    raw = data.get("themes") if isinstance(data, dict) else None
    if not isinstance(raw, list) or not raw:
        raise AnalyzerError("The AI returned no themes. Please try again.")
    cleaned = []
    seen = set()
    for t in raw:
        if isinstance(t, dict) and str(t.get("name", "")).strip():
            n = str(t["name"]).strip()
            if n.lower() not in seen and n.lower() != OTHER.lower():
                seen.add(n.lower())
                cleaned.append({"name": n, "description": str(t.get("description", "")).strip()})
    if len(cleaned) < 5:
        raise AnalyzerError(f"The AI proposed only {len(cleaned)} usable theme(s) (need 5-8). Try again.")
    return cleaned[:8]


def _canonical(label, allowed):
    t = str(label).strip().lower()
    for a in allowed:
        if a.lower() == t:
            return a
    return None


def _assign_batch(client, model, system_prompt, allowed, items):
    """items: list[(df_index, text)]. Returns ({idx: (theme, source)}, warnings)."""
    results, warnings, remaining = {}, [], list(items)
    for attempt in range(2):  # second pass retries only the unresolved rows
        if not remaining:
            break
        payload = {"themes": allowed,
                   "answers": [{"id": i + 1, "answer": text[:600]} for i, (_, text) in enumerate(remaining)]}
        try:
            data = call_llm_json(client, model, system_prompt, payload, max_tokens=2500)
        except AnalyzerError as e:
            if e.fatal:
                raise
            warnings.append(str(e))
            break
        rows = data.get("assignments") if isinstance(data, dict) else None
        if not isinstance(rows, list):
            warnings.append("The AI returned an unexpected structure for a batch.")
            continue
        by_id = {}
        for r in rows:
            try:
                by_id.setdefault(int(r["id"]), _canonical(r["theme"], allowed))
            except (KeyError, TypeError, ValueError):
                continue
        still = []
        for i, (idx, text) in enumerate(remaining):
            theme = by_id.get(i + 1)
            if theme:
                results[idx] = (theme, "ai")
            else:
                still.append((idx, text))
        remaining = still
    for idx, _ in remaining:  # guarantee exactly one label per answer
        results[idx] = (OTHER, "fallback")
    if remaining:
        warnings.append(f"{len(remaining)} answer(s) could not be labelled by the AI and were set to 'Other'.")
    return results, warnings


def assign_themes(client, model, df, themes, system_prompt, batch_size=20, progress=None):
    """Assign EVERY row to exactly one approved theme or 'Other'. Returns (tagged_df, warnings)."""
    allowed = [t["name"] for t in themes] + [OTHER]
    tagged = df.copy()
    tagged["theme"] = OTHER
    tagged["assignment_source"] = "blank"
    todo = [(i, tagged.at[i, "answer_clean"]) for i in tagged.index if tagged.at[i, "answer_clean"].strip()]
    batches = [todo[i:i + batch_size] for i in range(0, len(todo), batch_size)]
    warnings: list[str] = []
    for n, batch in enumerate(batches, 1):
        res, w = _assign_batch(client, model, system_prompt, allowed, batch)
        warnings += w
        for idx, (theme, src) in res.items():
            tagged.at[idx, "theme"] = theme
            tagged.at[idx, "assignment_source"] = src
        if progress:
            progress(n / len(batches))
    return tagged, warnings


def assignment_check(tagged: pd.DataFrame, themes) -> tuple[int, int, bool]:
    """(uploaded, assigned, ok). Assigned = rows with exactly one approved label or 'Other'."""
    allowed = {t["name"] for t in themes} | {OTHER}
    assigned = int(tagged["theme"].isin(allowed).sum())
    return len(tagged), assigned, assigned == len(tagged) and tagged["theme"].notna().all()


# ------------------------------------------------------------------ report
def theme_stats(tagged: pd.DataFrame, themes) -> pd.DataFrame:
    order = [t["name"] for t in themes] + [OTHER]
    s = pd.DataFrame({"theme": order})
    s["count"] = s["theme"].map(tagged["theme"].value_counts()).fillna(0).astype(int)
    s["share_pct"] = (s["count"] / max(len(tagged), 1) * 100).round(1)
    s["avg_satisfaction"] = s["theme"].map(tagged.groupby("theme")["satisfaction"].mean()).round(2)
    return s


def theme_by_group(tagged: pd.DataFrame) -> pd.DataFrame:
    pv = tagged.pivot_table(index="theme", columns="respondent_group", values="response_id",
                            aggfunc="count", fill_value=0)
    return pv.loc[pv.sum(axis=1).sort_values(ascending=False).index]


def pick_candidates(tagged: pd.DataFrame, theme: str, k: int = 3) -> list[dict]:
    sub = tagged[tagged["theme"] == theme]
    longer = sub[sub["answer_clean"].str.split().str.len() >= 6]
    sub = longer if not longer.empty else sub
    if sub.empty:
        return []
    target = sub["answer_clean"].str.len().median()
    sub = sub.assign(_d=(sub["answer_clean"].str.len() - target).abs()).sort_values(["_d", "response_id"]).head(k)
    return [{"qid": i + 1, "response_id": r.response_id, "group": r.respondent_group,
             "satisfaction": r.satisfaction, "quote": r.answer_clean}
            for i, r in enumerate(sub.itertuples())]


def md_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join("" if pd.isna(v) else str(v) for v in r) + " |")
    return "\n".join(lines)


def generate_report(client, model, tagged, themes, system_prompt) -> str:
    stats = theme_stats(tagged, themes)
    desc = {t["name"]: t["description"] for t in themes}
    cands = {th: pick_candidates(tagged, th) for th in stats.loc[stats["count"] > 0, "theme"]}
    payload = {
        "total_answers": len(tagged),
        "themes": [{"theme": th, "description": desc.get(th, "Answers that fit no other theme."),
                    "count": int(stats.loc[stats.theme == th, "count"].iloc[0]),
                    "avg_satisfaction": None if pd.isna(stats.loc[stats.theme == th, "avg_satisfaction"].iloc[0])
                    else float(stats.loc[stats.theme == th, "avg_satisfaction"].iloc[0]),
                    "candidates": [{"qid": c["qid"], "quote": c["quote"]} for c in cs]}
                   for th, cs in cands.items()],
    }
    data = call_llm_json(client, model, system_prompt, payload, max_tokens=2500)
    if not isinstance(data, dict) or not isinstance(data.get("themes"), list):
        raise AnalyzerError("The AI returned an unexpected report structure. Please try again.")
    insights = {str(x.get("theme", "")).lower(): x for x in data["themes"] if isinstance(x, dict)}
    by_grp = theme_by_group(tagged)
    n, now = len(tagged), pd.Timestamp.now().strftime("%Y-%m-%d %H:%M")
    _, assigned, ok = assignment_check(tagged, themes)

    L = ["# Survey Theme Report", "",
         f"_Generated {now} with model `{model}`. All counts and averages are computed with pandas; "
         "quotes are verbatim (anonymised) answers._", "",
         f"**Answers uploaded:** {n}  |  **Answers assigned:** {assigned}  |  "
         f"**Check:** {'OK - totals match' if ok else 'MISMATCH'}", "",
         "## Overall summary", "", str(data.get("overall_summary", "")).strip() or "(no summary returned)", "",
         "## Satisfaction by respondent group", "", md_table(satisfaction_by_group(tagged)), "",
         "## Themes at a glance", "",
         md_table(stats.rename(columns={"share_pct": "share_%", "avg_satisfaction": "avg_satisfaction"})), "",
         "## Theme details", ""]
    rank = stats[stats["count"] > 0].sort_values("count", ascending=False)
    for i, r in enumerate(rank.itertuples(), 1):
        ins = insights.get(r.theme.lower(), {})
        cs = cands.get(r.theme, [])
        pick = next((c for c in cs if c["qid"] == ins.get("qid")), cs[0] if cs else None)
        groups = " | ".join(f"{g}: {int(by_grp.loc[r.theme, g])}" for g in by_grp.columns)
        L += [f"### {i}. {r.theme} - {r.count} answers ({r.share_pct}%)", "",
              str(ins.get("insight", "")).strip() or "(no insight returned)", "",
              f"By group - {groups}  ", f"Average satisfaction: {r.avg_satisfaction}", ""]
        if pick:
            L += [f"> \"{pick['quote']}\"  ", f"> - {pick['group']}, satisfaction {int(pick['satisfaction']) if pd.notna(pick['satisfaction']) else 'n/a'}/5", ""]
    return "\n".join(L)


# --------------------------------------------------------- manual checking
def draw_review_sample(tagged: pd.DataFrame, n: int = 20, seed: int | None = None) -> pd.DataFrame:
    s = tagged[tagged["assignment_source"] != "blank"]
    s = s.sample(min(n, len(s)), random_state=seed)
    out = s[["response_id", "answer_clean", "theme"]].rename(columns={"answer_clean": "answer"}).copy()
    out["i_agree"] = False
    return out.reset_index(drop=True)


def agreement_rate(review: pd.DataFrame) -> float:
    return float(review["i_agree"].mean() * 100) if len(review) else 0.0
