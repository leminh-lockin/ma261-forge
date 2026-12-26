# Review of gen/pd_functions.py

15 families, ids unchanged. "By hand" gives a variant worked on paper, with parameters chosen from the family's allowed ranges.

- `domain_log_root`: wording fixed. By hand: ln(9-x²-y²)+√(y-1) gives x²+y²<9, y≥1. One reason and the idea spoke of a "numerator" although variant 0 has no fraction.
- `level_curve_radius`: reason fixed. By hand: x²+y²-2x+4y+4=8 gives (x-1)²+(y+2)²=9, r=3. One reason used a and b, which the student never sees; it now shows the numbers.
- `level_curve_identify`: ok, notation cleaned. By hand: 4x²+y²=c, c>0, ellipses. Solutions showed denominators such as c/1; now 4x²/c + y²/c = 1.
- `level_curve_parameter`: ok. By hand: x²+kxy+y² at (1,2), (3,1) gives 5+2k=10+3k, k=-5. The check does solve the same linear equation, but from direct evaluations of f, so I kept it.
- `level_curves_punctured`: wrong justification fixed. By hand: 4xy/(x²+y²) is 0 on y=0 and 2 on y=x, no limit. The correct option said the curves do not meet "because (0,0) is not in D"; the reason is that f has one value at each point. Option and solution step 1 corrected.
- `limit_algebraic`: two wrong distractors fixed. By hand: (3x²-12y²)/(x-2y) at (2,1) gives 12; (x+y-9)/(√(x+y)-3) gives 6. The values 2pk²b and 2cm² did not follow from their stated mistakes. They are now p(a+k²b) (18 in the first example) and c(m²+m) (12 in the second), and the reasons name the exact slip.
- `limit_parabolic_path`: ok. By hand: 3x²y/(x⁴+2y²) on y=2x² gives 6/9=2/3; all four distractors match their reasons.
- `limit_polar_squeeze`: reasons, hint and notation fixed. By hand: (2x²+2y²+x³-3y³)/(5(x²+y²)) gives 2/5; 3(1-cos 2r)/r² gives 6. Reasons used undefined b, c, d, k. The last hint (bound the θ terms) did not fit the 1-cos variant, which has no θ; hints now depend on the variant. Coefficients "1" and "-1" removed.
- `limit_find_error`: reason and notation fixed. By hand: 2x²y/(3x⁴+y²) is 0 on all lines and 1/2 on y=x². One reason used an undefined b; coefficients "1" and "-1" removed.
- `limit_exists_classify`: ok. By hand: 2x²y²/(x²+3y²) ≤ 2y² → 0; 2x²y/(x⁴+3y²) gives 1/2 on y=x². All other options in both modes checked in general form.
- `continuity_repair_value`: notation fixed. By hand: (2 sin 3u - u)/(4u) → 5/4. The stem could show "+ 1(x²+y²)"; the coefficient 1 is now omitted, and "linear term" became "term".
- `continuity_set`: stem grammar fixed. By hand: ln(y-2x²-1) is continuous for y>2x²+1. "On which largest subset ... is f continuous?" was poor English.
- `continuity_repairable_or_not`: ok. By hand: (3x²-y²)/(x²+y²) gives 3 and -1 on the axes, so no c works. Kind "invalid-use" is a loose fit ("concept" would be closer); left unchanged.
- `continuity_two_params`: ok. By hand: (4x²+ay²+x³)/(2x²+3y²) gives b=2, a=6. The check uses other angles than the solution, so it is independent.
- `continuity_implications`: mathematics ok, gap filled. By hand at (1,2): uv/(u²+v²) is separately continuous with diagonal limit 1/2; uv/(u²+v²)² is unbounded. The "continuous on a disk" option was rejected without an example; the reason and solution now give one (±(u²+v²) for x rational/irrational).

Skill ids and levels: all valid and reasonable, none changed.

## Verification

- `.venv/bin/python -m tools.audit gen.pd_functions --seeds 60` after the edits: 15 families, 900 items, 0 problems.
- The audit does not test whether a distractor's reason produces its value. That was checked by hand from the formulas in the code.
- Not done: printing rendered variants, because running ad hoc Python was not permitted in this session. Text was reviewed from the source templates.
