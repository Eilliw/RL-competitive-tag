# Fix the Results-Affecting Review Findings Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make the report say only what the data supports, fix the one script bug that stops the Q3 tournament from running on macOS/Windows, then commit, get an independent review, and re-run everything on fixed code.

**Architecture:** Triage the 11 findings in `docs/review/findings.md` by whether they change a *result or a claim about a result*. Fix those; fix the one reproducibility bug the rerun depends on; defer the rest. The "rerun" is an independent 5-seed retrain of A/B/C from the fixed commit in a scratch copy (never overwriting the committed `results/`), whose Q1/Q2 numbers decide the final wording of the league claim.

**Tech Stack:** Python 3.13 venv `.venv`, pytest, pandas, pandoc + xelatex (PDF), git.

**Spec:** `docs/review/findings.md` (findings 1, 8, 10, 11 are in scope) and `docs/review/walkthrough.md`. User request: "make a fix plan for these errors, focusing on fixing ones that actually affect the results. Commit, review and rerun."

## SCOPE CHANGE (user, after this plan was written): do NOT edit the report

The user said: "don't fix the report, just make a note of that for me when you create the presentation plan." Therefore:
- **Skip Task 3 and Task 5 entirely.** `REPORT/report.md` and `REPORT/report.pdf` are never modified. `docs/review/check_report_numbers.py` keeps its one expected FAIL (finding 1).
- **Replace them with Task 5′:** write `docs/review/presentation-notes.md` listing every report issue (findings 1, 8, 11, plus "the PDF cannot be rebuilt cleanly on this Mac and would be stale after any text edit") with the exact wording the slides should use instead, using the replicate numbers from Task 4 for the league claim. This file is the input for the later presentation guide.
- Task 6 commits become: (1) tournament fix [Task 1], (2) review tooling + notes (`tests/test_catmouse.py docs/review docs/superpowers`). No report commit.
- Task 8 Step 1 expects `check_report_numbers.py` to end `FAILED:` with exactly the one known T6 line (not `ALL CHECKS PASSED`).
- Everything else is unchanged.

## Triage (decided; do not reopen)

| # | Finding | Affects results? | Action |
|---|---|---|---|
| 11 | Report says "league helps robustness"; fresh seed-0 retrain did not reproduce | **Yes, a headline claim** | Replicate with 5 new seeds (Task 2/4), then reword (Task 5) |
| 1 | Report §5.5: "T6–T10 ... 0.41–0.66 vs E3"; T6 is 0.88 | **Yes, a stated number** | Reword (Task 3) |
| 8 | Learning-curve figure scores A in-distribution, B/C out-of-distribution; not stated | **Yes, interpretation of a figure** | One added sentence (Task 3) |
| 10 | `scripts/tournament.py` hangs on macOS/Windows (no `__main__` guard) | No (committed results were made on Linux), but blocks any Mac rerun | Fix with test (Task 1) |
| 2, 3, 4, 5, 6, 7, 9 | Boundary penalty not on slide, aggregate-only logging, Q3 reframed, README timing, stale paths in CSVs, label overlap in a PNG, untracked files | No | **Deferred**, left in `findings.md` |

No code bug was found that changes a committed number. State that plainly in the final report.

## Global Constraints

- Work on the **current branch** `review/wmachine-and-presentation`. **Never commit to `main`. Never push.** Check with `git branch --show-current` before every commit.
- Commit with explicit paths only (never `git add -A` / `git add .`). **Do not commit** `Cat_and_Mouse_Pitch.pdf` or `docs/pitch-analysis.md` (not ours; the user decides).
- **Never modify** anything under `results/`, `configs/`, `catmouse/`, `README.md`, `*.pt`. Files you may modify: `scripts/tournament.py`, `REPORT/report.md`, `REPORT/report.pdf` (gated, Task 5), `docs/review/*`, `tests/*`.
- Run everything from the repo root `/Users/wchuter/Documents/Code/CSCI/csci-4922/RL-competitive-tag` with `.venv/bin/python`; use absolute paths when changing directory, and `cd` back after.
- Scratch dir for all temp files: `/private/tmp/claude-501/-Users-wchuter-Documents-Code-CSCI-csci-4922-RL-competitive-tag/7131c6ec-5d96-4889-b561-b4d43310788a/scratchpad` (written `$S`; **expand to the full path in every command**). Do not use `rm -rf`; it is permission-denied here. Use fresh directory names instead.
- `scripts/eval.py`, `scripts/tournament.py`, `scripts/make_figures.py` write into `results/` **next to the script**. Never run them from the repo for the rerun; only run the copy in `$S/replicate`.
- Report wording rule: every number you write into the report must come from a command output in this plan.

## Review Focus

1. A script that uses `multiprocessing` must be safe to import (`tests/test_script_imports.py`, pins finding 10).
2. After the edits, `REPORT/report.md` must still agree with the CSVs (`docs/review/check_report_numbers.py` ends `ALL CHECKS PASSED`).
3. The edited report must not claim more than the *combined* committed + replicate evidence (Task 5 decision rule).
4. `REPORT/report.pdf` must never be replaced by a PDF with missing glyphs ("�" for ≤ ≈ → ≥ ∈). The committed PDF has 0; the Mac default build has 8.
5. The committed `results/` tree must be byte-identical before and after (Task 8 `git diff --stat -- results` is empty).

## File Structure

| File | Status | Responsibility |
|---|---|---|
| `tests/test_script_imports.py` | **already created, RED confirmed** | Import of `eval.py` / `tournament.py` must not run them |
| `docs/review/compare_replicate.py` | **already created and tested** | Prints committed-vs-replicate Q1/Q2 numbers (tested: committed vs itself reproduces the report's +0.41 ± 0.51) |
| `scripts/tournament.py` | Task 1 modifies | Wrap body in `main()` + `__main__` guard |
| `docs/review/check_report_numbers.py` | Task 3 modifies | Match the corrected report sentence |
| `REPORT/report.md` | Tasks 3, 5 modify | Corrected claims |
| `REPORT/report.pdf` | Task 5, only if the glyph gate passes | Rebuilt deliverable |
| `docs/review/findings.md` | Task 4, 5 append | Status of each finding, replicate result |

---

### Task 1: Fix `scripts/tournament.py` import safety (finding 10)

**Files:**
- Modify: `scripts/tournament.py`
- Test: `tests/test_script_imports.py` (exists)

**Interfaces:**
- Produces: `main() -> None` in `scripts/tournament.py`; command line unchanged (`--run`, `--episodes`, `--max-ckpts`, `--include-g0`, `--workers`). Output file and format unchanged.

- [ ] **Step 1: Confirm RED**

Run: `.venv/bin/python -m pytest tests/test_script_imports.py -q`
Expected: `1 failed, 1 passed`; the failure is `FileNotFoundError: ... '/nonexistent/config.json'` for `[tournament]`.

- [ ] **Step 2: Implement.** In `scripts/tournament.py`, keep the module docstring and the imports (through `from catmouse.jobs import run_jobs`) at module level. Move everything from `ap = argparse.ArgumentParser()` to the final `print(df.pivot(...))` into `def main() -> None:` (same logic, same variable names, indented one level), then end the file with `if __name__ == "__main__":\n    main()`. Do not change any behaviour or output path.

- [ ] **Step 3: Verify GREEN**

Run: `.venv/bin/python -m pytest tests -q`
Expected: `13 passed` (11 existing + 2 new), one mpe2 RuntimeWarning is normal.

- [ ] **Step 4: Verify it is a pure refactor** (diff must show only indentation, the new `def main`/guard lines):

Run: `git diff -w --stat -- scripts/tournament.py` then `git diff -w -- scripts/tournament.py | grep -E '^[+-]' | grep -vE '^(\+\+\+|---)'`
Expected: only `def main() -> None:`, `if __name__ == "__main__":` and `main()` lines added; no other changed lines.

- [ ] **Step 5: Commit**

```bash
git branch --show-current   # expect review/wmachine-and-presentation
git add scripts/tournament.py tests/test_script_imports.py
git commit -m "Fix tournament.py hanging on macOS/Windows: add __main__ guard (spawn re-imported the script in every Pool worker)"
```

---

### Task 2: Start the independent 5-seed replication (background)

**Files:**
- Create (scratch only): `$S/replicate/` containing `catmouse/`, `configs/`, `scripts/` copied from the **committed fixed tree**, plus empty `results/`.

**Interfaces:**
- Consumes: Task 1's commit (so `scripts/tournament.py` is the fixed one).
- Produces: `$S/replicate/results/runs/{A_fixed,B_latest,C_league}_s{0..4}/` and logs `$S/replicate/train_<run>_s<seed>.log`.

- [ ] **Step 1: Copy the committed tree** (fresh directory name; this copies the working tree, which equals HEAD for these three folders):

Run: `mkdir -p $S/replicate/results && rsync -a catmouse configs scripts $S/replicate/ && ls $S/replicate`
Expected: `catmouse configs results scripts`. Then verify the fix is in the copy: `grep -c "def main" $S/replicate/scripts/tournament.py` prints `1`.

- [ ] **Step 2: Launch all 15 runs, 8 in parallel, in the background** (Bash tool with `run_in_background: true`; you will be notified; do not poll). Expect about 8–10 min total (one run took 2.6–3.0 min with 3 in parallel on this Mac):

```bash
cd $S/replicate && for s in 0 1 2 3 4; do for c in A_fixed B_latest C_league; do echo "$c $s"; done; done | xargs -P 8 -L 1 sh -c '/Users/wchuter/Documents/Code/CSCI/csci-4922/RL-competitive-tag/.venv/bin/python scripts/train.py --config configs/$0.yaml --seed $1 > train_$0_s$1.log 2>&1'
```

- [ ] **Step 3: Continue with Task 3 while this runs.**

---

### Task 3: Fix the report's stated number and add the figure caveat (findings 1, 8)

**Files:**
- Modify: `REPORT/report.md`, `docs/review/check_report_numbers.py`

- [ ] **Step 1: Edit `REPORT/report.md` §5.5 (finding 1).** Replace exactly this text (it spans a line break, keep the two leading spaces of the second line):
```
**only 0.41–0.66 against
  E3**.
```
with:
```
**only 0.41–0.66 against
  E3 for T7–T10** (T6 scores 0.88).
```

- [ ] **Step 2: Edit `REPORT/report.md` §5.2 (finding 8).** After the sentence ending `(0.72–0.81 survival vs. 0.63).` (last line of the paragraph that starts "After generation 5") append this sentence on the same line, preceded by one space:
`Note that run A's curves are measured against the opponent it trained on, while B and C never saw the scripted opponents.`

- [ ] **Step 3: Update `docs/review/check_report_numbers.py` so it matches the corrected text.** Delete the two checks whose labels start `C: T6-T10 vs E3 min` and `C: T6-T10 vs E3 max` and the comment line `# KNOWN DISCREPANCY ...`; in their place add exactly:
```python
check("C: T7-T10 vs E3 min (report 0.41)", m.loc[7:10, 3].min(), 0.41, 0.006)
check("C: T7-T10 vs E3 max (report 0.66)", m.loc[7:10, 3].max(), 0.66, 0.006)
check("C: T6 vs E3 (report 0.88)", m.loc[6, 3], 0.88, 0.006)
```

- [ ] **Step 4: Verify**

Run: `.venv/bin/python docs/review/check_report_numbers.py | tail -2; echo exit=$?`
Expected: last lines `ALL CHECKS PASSED` and `exit=0` (it printed `FAILED:` before this task).

---

### Task 4: Evaluate the replication and compare it with the committed results

**Files:**
- Modify: `docs/review/findings.md` (append)

**Interfaces:**
- Consumes: Task 2 output (**wait for its completion notification first**).
- Produces: `$S/replicate/results/eval/*.csv` incl. `summary_paired.csv`; the `compare_replicate.py` output used by Task 5.

- [ ] **Step 1: Confirm all 15 runs finished cleanly**

Run: `ls $S/replicate/results/runs | wc -l; grep -il traceback $S/replicate/train_*.log | wc -l; tail -qn 1 $S/replicate/train_*.log | grep -c "gen 10"`
Expected: `15`, `0`, `15`. Anything else: stop and report the failing log.

- [ ] **Step 2: Run the full evaluation pipeline inside the copy** (these write to `$S/replicate/results`, not the repo). From `$S/replicate`, with `PY=/Users/wchuter/Documents/Code/CSCI/csci-4922/RL-competitive-tag/.venv/bin/python`:
```
$PY scripts/eval.py baselines
$PY scripts/eval.py curves
$PY scripts/eval.py heldout
$PY scripts/eval.py forgetting
$PY scripts/tournament.py --run $S/replicate/results/runs/C_league_s0
$PY scripts/tournament.py --run $S/replicate/results/runs/B_latest_s0
$PY scripts/make_figures.py
```
Expected: each prints `wrote ...`; the two tournaments print a 10x10 table and **finish in under 2 min each** (this is the live proof that finding 10 is fixed: before the fix they never finished on this Mac); `make_figures.py` writes `summary_paired.csv`. Run each command in the foreground with the tool timeout set to 300000; if one has not finished by then, stop it (`TaskStop`), `pkill -f "multiprocessing.spawn"`, and report: the fix did not work.

- [ ] **Step 3: Compare**

Run (from the repo root): `.venv/bin/python docs/review/compare_replicate.py $S/replicate/results`
Expected: a paired-difference table and the "vs FLEE only" block, committed vs replicate columns. Save the full output; Task 5 quotes it.

- [ ] **Step 4: Directional checks on every replicate seed**

Run: `for s in 0 1 2 3 4; do echo "seed $s"; .venv/bin/python docs/review/check_rerun.py $S/replicate/results $s | grep -E "FAIL|ALL"; done`
Expected: `ALL DIRECTIONAL CHECKS PASSED` for most seeds. A `FAIL` line is a *finding*, not something to fix: record it in `findings.md` and continue.

- [ ] **Step 5: Append the compare output and the per-seed result to `docs/review/findings.md`** under a new heading `## Independent 5-seed replication (fresh training on this Mac, fixed code)`, in a code block, followed by two sentences stating whether C−B vs flee has a confidence interval that excludes 0 in the replicate.

---

### Task 5: Reword the league claim from the combined evidence (finding 11); rebuild the PDF if safe

**Files:**
- Modify: `REPORT/report.md`, `REPORT/report.pdf` (gated), `docs/review/findings.md`

**Interfaces:**
- Consumes: the `C-B` line of the "vs FLEE only" block from Task 4 Step 3. Call its replicate value `R_MEAN ± R_CI` (two decimals, e.g. `+0.12 ± 0.30`).

- [ ] **Step 1: Decision rule (apply mechanically).** The league advantage against flee counts as **replicated** only if *both* the committed value (+0.41 ± 0.51) and the replicate's C−B value are positive *and* the replicate's interval excludes 0 (`R_MEAN − R_CI > 0`). Otherwise it is **not replicated**. Note the result in `findings.md` under finding 11.

- [ ] **Step 2: Edit `REPORT/report.md` §5.3.** Replace `**Q2: no overall difference, but the league helps robustness.**` with:
  - if **not replicated** (default): `**Q2: no overall difference; a league benefit against unfamiliar opponents is suggestive, not established.**`
  - if **replicated**: `**Q2: no overall difference; the league helps against unfamiliar opponents (replicated on a second set of seeds).**`

  Then replace the two sentences `Latest-only self-play overfits to the current partner's style. The league slows that down without making the agent weaker against learned opponents.` with: `A plausible explanation is that latest-only self-play overfits to the current partner's style and the league slows that down without making the agent weaker against learned opponents, but we did not test this directly.`

- [ ] **Step 3: Edit `REPORT/report.md` §6 "Other limitations".** After the sentence `and several effects (C vs. B against flee) are suggestive\nrather than significant.` insert (same paragraph): ` A second, independent set of 5 seeds (same code and configs, trained on a different machine) gave C − B against flee = R_MEAN ± R_CI, against +0.41 ± 0.51 for the original seeds.` using the real numbers from Task 4.

- [ ] **Step 4: Verify the report still agrees with the data**

Run: `.venv/bin/python docs/review/check_report_numbers.py | tail -1`
Expected: `ALL CHECKS PASSED`.

- [ ] **Step 5: Gated PDF rebuild.** Build to scratch first: `cd /Users/wchuter/Documents/Code/CSCI/csci-4922/RL-competitive-tag/REPORT && pandoc report.md -o $S/report_new.pdf --pdf-engine=xelatex; cd ..`. Then count broken glyphs: `pdftotext $S/report_new.pdf - | grep -c "�"`.
  - If the count is `0`: `cp $S/report_new.pdf REPORT/report.pdf`, and check `pdfinfo REPORT/report.pdf | grep Pages` is between 9 and 12.
  - If the count is **not 0** (expected on this Mac: the default font has no ≤ ≈ → ≥ ∈; the committed PDF was built elsewhere and has 0): **do not replace `REPORT/report.pdf`.** Record in `findings.md` as a new finding: "`REPORT/report.pdf` is out of date relative to `REPORT/report.md` (§5.2, §5.3, §5.5, §6); rebuild with `cd REPORT && pandoc report.md -o report.pdf --pdf-engine=xelatex` on a machine whose LaTeX fonts include ≤ ≈ → ≥ ∈ (the teammate's Linux setup produced a clean one)." Tell the user in the final message that **the PDF must be rebuilt before submission**.

---

### Task 6: Commit

**Files:** commits only.

- [ ] **Step 1: Commit the review tooling and evidence**
```bash
git branch --show-current   # expect review/wmachine-and-presentation
git add tests/test_catmouse.py docs/review docs/superpowers
git commit -m "Add independent review: unit tests, report-number checks, rerun comparison, findings and walkthrough"
```
- [ ] **Step 2: Commit the report corrections** (add `REPORT/report.pdf` only if Task 5 Step 5 replaced it)
```bash
git add REPORT/report.md
git commit -m "Report: correct T6 vs E3 range, caveat learning-curve figure, reword league claim to match evidence"
```
- [ ] **Step 3: Verify**

Run: `git log --oneline -4; git status --short`
Expected: three new commits on top of `7e47eca`; status shows only `?? Cat_and_Mouse_Pitch.pdf` and `?? docs/pitch-analysis.md`.

---

### Task 7: Independent review (Opus) and one fix pass

- [ ] **Step 1: Build the review package:** `git diff 7e47eca..HEAD --stat > $S/review_stat.txt; git diff 7e47eca..HEAD -- scripts REPORT tests docs/review/*.py > $S/review.diff; wc -l $S/review.diff`.
- [ ] **Step 2: Dispatch ONE reviewer with the Agent tool, `model: "opus"`, `subagent_type: "general-purpose"`.** Prompt it with: the paths `$S/review.diff`, `docs/review/findings.md`, this plan; the instruction "review for correctness and for claims in `REPORT/report.md` that are stronger than the evidence in `results/eval/*.csv` and `docs/review/findings.md`; report Critical / Important / Minor with file:line and a failing scenario; do not edit files"; and the five lines of this plan's Review Focus verbatim.
- [ ] **Step 3: Sort the findings.** Critical and Important: fix in ONE pass, each with a test or a re-run command that fails first and passes after, then run `.venv/bin/python -m pytest tests -q` and `.venv/bin/python docs/review/check_report_numbers.py | tail -1`; commit with message `Address review findings`. Minor: list them in the final message under "Deferred minors"; do not fix.

---

### Task 8: Final rerun on the committed HEAD

- [ ] **Step 1: Everything green**

Run: `.venv/bin/python -m pytest tests -q | tail -1; .venv/bin/python docs/review/check_report_numbers.py | tail -1`
Expected: `13 passed` and `ALL CHECKS PASSED`.

- [ ] **Step 2: Committed evidence untouched**

Run: `git diff 7e47eca..HEAD --stat -- results configs catmouse README.md | tail -1; git diff --stat -- results | wc -l`
Expected: both empty / `0`. Any output means a forbidden file changed: stop and report.

- [ ] **Step 3: Exact-reproduction check of the committed final agents still holds**

Run: `.venv/bin/python scripts/eval.py match --tagger tagger_final.pt --evader flee | grep -E "^tag_rate"` and the same with `random`.
Expected: `0.805` and `0.785`.

- [ ] **Step 4: Final message to the user (under 250 words):** one line per finding in scope (fixed / reworded / deferred), the replicate result in one sentence with the numbers, whether the league claim ended up "replicated" or "suggestive", whether `REPORT/report.pdf` was rebuilt or must be rebuilt, the review outcome, and the list of deferred findings. Mention the branch name and that nothing was pushed.
