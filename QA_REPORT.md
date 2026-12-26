# QA report

Run on 26 December 2026 on this computer (Ubuntu, Python 3.12, Chromium).

## Automated tests

`.venv/bin/python -m pytest tests` runs all of them.

| File | What it proves |
|---|---|
| `test_app.py` | Exam questions never appear in practice. An answer cannot be sent twice. Mastery needs unaided success on several question types and days. Plan length, textbook pages and topic counts are right. Every formula renders. No question picture is cut off. Briggs exercises all have a solution, and self-grading alone never proves a skill. |
| `test_e2e.py` | A new student in a real browser: diagnostic with an "I don't know", plan, lesson, lecture seeking to the right second, a wrong and a right answer, mistake notebook, a complete timed mock with a reload in the middle, correct score, restart, same progress. Also seven pages at phone width without sideways scrolling, and no browser errors. A second journey opens a Briggs exercise, grades it wrong, finds it in the mistake notebook and redoes it. A third skips and removes exams, leaves a session and resets the app, and compares the Progress page each time. |
| `test_runner.py` | The overnight queue survives crashes, timeouts, failed checks and agent limits. |

## Bug hunts

These run on throwaway data and take one or two minutes each.

- `tools/stress.py items`: every question graded with every option.
- `tools/stress.py papers`: every past exam answered all right, all wrong and empty.
- `tools/stress.py sim:good:2`: a simulated student follows the plan for 21 days (also `perfect`, `weak`, `none`).
- `tools/stress.py fuzz`: 1,500 nonsense requests.
- `tools/crawl.py 8271 pages`: every lesson, skill, lecture and exam result page in a browser (also `phone`).
- `tools/crawl.py 8271 families`: one question of every generated family on a phone, with its solution.
- `tools/crawl.py 8271 monkey 1`: random clicking. `outage` kills the server during an exam and a session.

Results of the last delivery check are in `state/gate.log`.

## Found and fixed during QA

- Three past papers showed exam rules as questions, because the rules are numbered too.
- Tall formulas were cut at the top of some past questions, and figures printed above a question were missing. Pictures now follow the ink on the page, and a test checks all 701.
- Problems that share one introduction ("For problems 8 and 9 let...") lost it. It is now part of both pictures.
- Two official keys do not fit the printed question (Spring 2023 final 19, Fall 2001 final 10). Both answers score there, and the review says why.
- The diagnostic did not end when the bank ran out of new questions.
- Stopping the app while a lecture was open could leave the old server running.
- Some Briggs exercises lost their last lines, and section 13.6 received instructions from the chapter review. `tools/check_briggs.py` now checks the picture edges.
- Choosing a wrong option on a past Purdue question caused a server error, and submitting such a paper stopped halfway.
- Opening a past paper and submitting it empty counted every question as wrong. Exams and sessions can now be left or removed without a trace in progress.
- "Vector operations" has no exam-level question, so it could never become Mastered and the top readiness level was out of reach.
- Two simultaneous clicks could record an answer twice. Changes now happen one at a time.
- A half-written backup could stop the app from starting. A damaged progress file is now set aside and the newest good copy restored.
- Finishing a repair could add another one to the same day, so the daily plan might never end. It now holds two at most.
- Changing the study pace had no effect until the next day.
- Enter did nothing on some focused buttons, and the "not responding" message stayed after the app came back.
- One long formula made a results page scroll sideways on phones.
- The Progress page scrolled sideways on phones.
- Tables inside questions appeared as raw text, and some formulas showed doubled signs such as `x--3`.
- The mistake notebook crashed on opening.

## Not tested

- Firefox, Safari, macOS and Windows
- Screen readers. Labels, focus and live regions exist, but nobody has listened to them.
- Use by a real student over several weeks. The learner model follows published ideas but is not calibrated on data.
