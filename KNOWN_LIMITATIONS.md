# Known limitations

**Predicting your exam**
- No past MA 26100 credit exam is public. The app relies on regular MA 261 exams and on the 52 practice problems in Purdue's credit exam study guide.
- That guide is from June 2011 and describes 25 questions. Purdue's current page says 20 questions and 85% to pass; the app follows the current page.
- The readiness level reports practice evidence. It is not a probability of passing.

**Questions**
- Question families were written by AI agents and checked by code, and a second agent reviewed modules as listed in MATHEMATICAL_AUDIT.md. No human instructor has reviewed them.
- Items in one family share an idea. The number of families, not items, shows how varied the practice is.
- Levels and time estimates are judgments, not measurements from students.

**Past exams**
- Scanned papers, papers without an official key and papers whose key could not be confirmed are archived but not used. SOURCE_MANIFEST.json gives the status of each one.
- Past questions are shown as pictures of the original, so screen readers cannot read the formulas.
- Worked steps for past questions were written by AI and appear only when they reach Purdue's official answer.

**Lectures**
- Transcripts were made by a speech model and contain errors, mostly in formulas. Clip boundaries can be off by some seconds.
- Lectures come from Spring 2023. Their order matches the Fall 2026 schedule.

**Textbook**
- Briggs exercises and solutions are pictures cut from the PDFs on this computer. They stay in `data/briggs/` and are never uploaded.
- You grade these exercises yourself, so they move the skill estimate a little and never prove mastery or readiness.
- The recommended exercises were chosen by an AI from the exercise lists, to match past exam topics.
- The solutions manual has its own mistakes, for example an unfinished solution for 12.1.45. Five of 2,666 exercises are left out: 14.5.85 has no solution, and four in 16.2 could not be separated cleanly.
- The checks look for cut edges and wrong numbers. Only samples were compared by eye.
- Change of variables (16.7) is not on the official schedule and is not taught.

**Reddit**
- The four r/Purdue threads refused automated access (HTTP 403), so they were not used.

**Software**
- One learner, one computer, no account and no sync.
- 3D pictures need WebGL. Lecture files must stay in `~/Downloads/Chenflix_MA261`.
- Tested in Chromium on Linux only.
