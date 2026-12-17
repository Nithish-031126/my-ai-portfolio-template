"""Offline tests (no network, no API key): validation, anonymisation, pandas counts and the
'every answer gets exactly one theme' rule, using a fake Groq client that misbehaves on purpose."""
import json
from types import SimpleNamespace

import pandas as pd
import pytest

import analyzer as az

THEMES = [{"name": n, "description": ""} for n in
          ["Teaching Quality", "Facilities", "Communication", "Fees", "Workload"]]


class AuthenticationError(Exception):
    pass


class FakeClient:
    """Returns scripted replies; each reply is a str (content) or an Exception to raise."""
    def __init__(self, replies):
        self.replies, self.calls = list(replies), 0
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kw):
        self.calls += 1
        r = self.replies.pop(0) if self.replies else self.replies_default(kw)
        if isinstance(r, Exception):
            raise r
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=r))])

    def replies_default(self, kw):  # echo: label every answer "Fees"
        payload = json.loads(kw["messages"][1]["content"])
        return json.dumps({"assignments": [{"id": a["id"], "theme": "Fees"} for a in payload["answers"]]})


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    monkeypatch.setattr(az, "SLEEP", lambda s: None)


def make_df(n=45, blanks=()):
    rows = [[f"R{i}", "student" if i % 2 else "Staff", "q", "" if i in blanks else f"answer number {i} about things",
             (i % 5) + 1] for i in range(n)]
    df, _ = az.validate_dataframe(pd.DataFrame(rows, columns=az.REQUIRED_COLUMNS))
    return df


# ---------------- data validation
def test_t01_missing_columns_clear_error():
    with pytest.raises(az.AnalyzerError, match="Missing required column"):
        az.validate_dataframe(pd.DataFrame({"a": [1]}))

def test_t02_empty_dataframe_error():
    with pytest.raises(az.AnalyzerError, match="no data rows"):
        az.validate_dataframe(pd.DataFrame(columns=az.REQUIRED_COLUMNS))

def test_t03_empty_file_error(tmp_path):
    p = tmp_path / "e.csv"; p.write_text("")
    with pytest.raises(az.AnalyzerError, match="empty"):
        az.read_csv(p)

def test_t04_duplicate_ids_rejected():
    df = pd.DataFrame([["1", "Student", "q", "a", 3], ["1", "Staff", "q", "b", 4]], columns=az.REQUIRED_COLUMNS)
    with pytest.raises(az.AnalyzerError, match="unique"):
        az.validate_dataframe(df)

def test_t05_bad_satisfaction_warns_not_crashes():
    df = pd.DataFrame([["1", "Student", "q", "a", 9], ["2", "Staff", "q", "b", "x"], ["3", "Parent", "q", "c", 4]],
                      columns=az.REQUIRED_COLUMNS)
    out, warns = az.validate_dataframe(df)
    assert out["satisfaction"].isna().sum() == 2 and warns

def test_t06_satisfaction_average_by_group_uses_pandas():
    df = make_df(10)
    g = az.satisfaction_by_group(df).set_index("respondent_group")
    assert g["responses"].sum() == 10

# ---------------- anonymisation
@pytest.mark.parametrize("text,gone", [
    ("mail me at a.b@x.com", "a.b@x.com"),
    ("call 98765 43210 now", "98765"),
    ("My name is Priya Raman and", "Priya"),
    ("Ms. Lakshmi never replies", "Lakshmi"),
    ("Roll no 21CS104 here", "21CS104"),
    ("see www.example.org/x", "example.org"),
])
def test_t07_redaction(text, gone):
    assert gone not in az.redact(text)

def test_t08_redaction_keeps_normal_text():
    assert az.redact("The fees are too high.") == "The fees are too high."

# ---------------- AI rule: exactly one theme per answer, totals match
def test_t09_happy_path_total_equals_uploaded():
    df = make_df(45)
    tagged, _ = az.assign_themes(FakeClient([]), "m", df, THEMES, "sys", batch_size=20)
    up, assigned, ok = az.assignment_check(tagged, THEMES)
    assert ok and up == assigned == 45 and tagged["theme"].value_counts().sum() == 45

def test_t10_invalid_theme_name_is_retried_then_other():
    df = make_df(3)
    bad = json.dumps({"assignments": [{"id": 1, "theme": "Made Up"}, {"id": 2, "theme": "fees"}, {"id": 3, "theme": "Made Up"}]})
    fixed = json.dumps({"assignments": [{"id": 1, "theme": "Workload"}]})
    c = FakeClient([bad, fixed, bad])
    tagged, warns = az.assign_themes(c, "m", df, THEMES, "sys")
    assert az.assignment_check(tagged, THEMES)[2]
    assert tagged.loc[1, "theme"] == "Fees"            # case-insensitive match
    assert set(tagged["assignment_source"]) <= {"ai", "fallback"}

def test_t11_missing_ids_are_recovered():
    df = make_df(4)
    partial = json.dumps({"assignments": [{"id": 1, "theme": "Fees"}, {"id": 2, "theme": "Fees"}]})
    tagged, _ = az.assign_themes(FakeClient([partial]), "m", df, THEMES, "sys")
    assert az.assignment_check(tagged, THEMES)[2] and (tagged["assignment_source"] == "ai").all()

def test_t12_invalid_json_falls_back_to_other_and_totals_hold():
    df = make_df(5)
    tagged, warns = az.assign_themes(FakeClient(["not json"] * 12), "m", df, THEMES, "sys")
    assert (tagged["theme"] == "Other").all() and az.assignment_check(tagged, THEMES)[2] and warns

def test_t13_blank_answers_never_sent_to_llm():
    df = make_df(6, blanks={1, 3})
    c = FakeClient([])
    tagged, _ = az.assign_themes(c, "m", df, THEMES, "sys")
    assert (tagged.loc[[1, 3], "theme"] == "Other").all() and (tagged.loc[[1, 3], "assignment_source"] == "blank").all()
    assert len(tagged) == 6

def test_t14_bad_api_key_is_fatal_with_clear_message():
    with pytest.raises(az.AnalyzerError, match="GROQ_API_KEY") as e:
        az.assign_themes(FakeClient([AuthenticationError("401")]), "m", make_df(3), THEMES, "sys")
    assert e.value.fatal

def test_t15_api_outage_degrades_gracefully():
    c = FakeClient([RuntimeError("boom")] * 12)
    tagged, warns = az.assign_themes(c, "m", make_df(4), THEMES, "sys")
    assert (tagged["theme"] == "Other").all() and warns

def test_t16_json_in_code_fence_is_parsed():
    assert az.parse_json('```json\n{"a": 1}\n```') == {"a": 1}

# ---------------- themes & report
def test_t17_propose_themes_needs_five():
    few = json.dumps({"themes": [{"name": "A", "description": ""}, {"name": "B", "description": ""}]})
    with pytest.raises(az.AnalyzerError, match="only 2"):
        az.propose_themes(FakeClient([few]), "m", ["x"], "sys")

def test_t18_propose_themes_trims_to_eight_and_drops_other():
    names = [f"T{i}" for i in range(10)] + ["Other"]
    reply = json.dumps({"themes": [{"name": n, "description": ""} for n in names]})
    out = az.propose_themes(FakeClient([reply]), "m", ["x"], "sys")
    assert len(out) == 8 and all(t["name"] != "Other" for t in out)

def test_t19_clean_themes_enforces_5_to_8():
    with pytest.raises(az.AnalyzerError):
        az.clean_themes([{"name": "A"}] * 3)
    with pytest.raises(az.AnalyzerError):
        az.clean_themes([{"name": f"T{i}"} for i in range(9)])

def test_t20_report_counts_come_from_pandas_and_quotes_are_verbatim():
    df = make_df(30)
    tagged, _ = az.assign_themes(FakeClient([]), "m", df, THEMES, "sys")  # all "Fees"
    llm = json.dumps({"overall_summary": "S", "themes": [{"theme": "Fees", "insight": "I", "qid": 2}]})
    md = az.generate_report(FakeClient([llm]), "m", tagged, THEMES, "sys")
    assert "Fees - 30 answers (100.0%)" in md and "OK - totals match" in md
    quote_line = next(l for l in md.splitlines() if l.startswith('> "'))
    assert quote_line.split('"')[1] in set(tagged["answer_clean"])

def test_t21_agreement_rate():
    r = az.draw_review_sample(az.assign_themes(FakeClient([]), "m", make_df(30), THEMES, "s")[0], 20, seed=1)
    r.loc[:14, "i_agree"] = True
    assert len(r) == 20 and az.agreement_rate(r) == 75.0

def test_t22_sample_csv_valid_and_at_least_150_rows():
    df, _ = az.validate_dataframe(az.read_csv("data/survey_responses.csv"))
    assert len(df) >= 150 and df["response_id"].is_unique
    assert not df["answer_clean"].str.contains("@example.com|98765|Priya Raman", regex=True).any()
