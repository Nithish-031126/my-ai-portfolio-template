# Test Log

Test inputs: **22 offline tests + 13 live prompt tests = 35**. Pass / fail recorded below.

## Part A - Offline tests (no API key needed): `python -m pytest -v`

These use a fake Groq client that deliberately misbehaves (bad JSON, missing ids, invented theme names,
auth failure, outage) to prove the app still produces exactly one label per answer.

**Result: 27 passed, 0 failed** (22 test functions; test_t07 has 6 parametrised inputs).

| ID | Test | Result |
|---|---|---|
| T01 | CSV with wrong columns -> clear "Missing required column" error | PASS |
| T02 | CSV with header only (no rows) -> clear error | PASS |
| T03 | Completely empty file -> clear error | PASS |
| T04 | Duplicate response_id rejected | PASS |
| T05 | Satisfaction 9 / "x" -> warning, ignored in averages, no crash | PASS |
| T06 | Satisfaction averages by group computed with pandas | PASS |
| T07 | Redaction of email, phone, "my name is X", "Ms. X", roll no, URL (6 inputs) | PASS |
| T08 | Normal text is not altered by redaction | PASS |
| T09 | 45 answers, batches of 20 -> assigned total == uploaded total | PASS |
| T10 | Invented theme name -> retried, then "Other"; case-insensitive match works | PASS |
| T11 | Model skips ids -> missing ones recovered on retry | PASS |
| T12 | Invalid JSON from model -> all "Other", totals still match, warning shown | PASS |
| T13 | Blank answers never sent to the LLM, labelled "Other" | PASS |
| T14 | Invalid API key -> fatal error with clear message | PASS |
| T15 | API outage -> graceful fallback, totals still match | PASS |
| T16 | JSON wrapped in a code fence is parsed | PASS |
| T17 | Theme proposal with <5 themes rejected | PASS |
| T18 | Theme proposal with >8 trimmed to 8; "Other" removed | PASS |
| T19 | Approved list must be 5-8 themes | PASS |
| T20 | Report counts come from pandas; quote is a verbatim answer | PASS |
| T21 | Agreement rate computed correctly (15/20 = 75%) | PASS |
| T22 | Sample CSV valid, >=150 rows, PII removed after redaction | PASS |

Also verified: the Streamlit UI was driven end-to-end (load sample -> propose -> assign -> report) with
Streamlit's `AppTest` and a fake client: no exceptions, 180/180 assigned.

## Part B - Live prompt tests (real Groq model, includes the two required edge cases)

Run `python run_tests.py` after adding your key to `.env`. It fills the section below.
Edge cases covered: **L04/L05 one-word answers**, **L07/L08 answers that fit two themes**.

<!-- LIVE-START -->
_Not run yet. Run `python run_tests.py` and this section is filled automatically._
<!-- LIVE-END -->

## Prompt improvement (ONE change) and re-test

- **Change:** `prompts/02_assign_themes_v1.txt` -> `v2`: added exactly one rule - *"If an answer fits more than one
  theme, choose the theme of the MAIN concern (stressed most or mentioned first). Never return two labels."*
- **Why:** two-theme answers (L07, L08) are where labelling is least consistent.
- **Result:** _fill in after running Part B - compare v1 vs v2 pass counts and say honestly whether it helped
  (including "no change" or "worse" if that is what you see)._

## Manual agreement check (20 assignments)

Use section 6 of the app (random 20 answers, tick the ones where you agree).

- Agreement: _\_\_ / 20 = \_\_%_  (fill in)
- Notes on disagreements: _fill in_
