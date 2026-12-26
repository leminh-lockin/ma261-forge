# Review of gen/curves_length.py

No wrong answer, second correct option, or wrong skill id was found in the 13 families. One variant of each was worked by hand (values in brackets), and every distractor formula was derived from its stated reason. The fixes concern notation, skipped solution steps, wording, and labels.

- `polynomial_speed`: fixed. [a=4, b=3: L=48] The solution now shows the perfect square and the antiderivative, a coefficient of 1 is no longer printed, and the first-coordinate reason now says "size of the net change" because the signed change is negative.
- `helix_turns`: fixed. [radius 5, rise 12, w=2, 2 turns: 52π] "1 complete turns" corrected; r'(t) added to the solution; the unclear "unwrapped slope vector" reason rewritten; kind changed from multi-topic to compute, since it uses one skill.
- `retracing`: wording fixed. [amplitude (8, 6): 10+20+10=40] "in increasing time" and "Which is the total length" corrected; the solution now says "successive distances".
- `integral_choice`: fixed. [⟨t, 2t³/3, 5t²/2⟩: speed √(1+4t⁴+25t²)] Two distractors showed a sum before dt without parentheses, now added. Level 3 to 2: one differentiation and a choice, with no integration.
- `line_parameter`: ok. [direction (-4, 3, 0), speed 5: ⟨1-4s/5, -1+3s/5, 2⟩]
- `nonlinear_arc_map`: solution fixed. [(8, 6), c=3: 10t²-90] The speed was stated without derivation; r'(t) and its norm are now shown.
- `unit_speed_circle`: ok. [R=7: angular rate 1/7]
- `circle_curvature`: ok. [R=2, w=3: 1/2]
- `helix_curvature`: solution fixed. [radius 5, rise 12, w=2: 520/26³=5/169] The cross product was skipped; r', r'' and r'×r'' are now shown.
- `graph_curvature`: level 3 to 2. [y''=5, y'=1: 5/2^(3/2)=5√2/4] Mathematics ok; it is a direct use of one formula at x=0.
- `reverse_reparametrization`: ok. [R=2, rate 2: (4, 1/2)]
- `unit_speed_orthogonality`: level 4 to 3. [radius 5, rise 12: r'·r''=0] Mathematics ok; it needs one idea, not several steps.
- `inward_offset`: wording fixed. [R=6, d=2: (2/3, 1/4)] "Its unsigned curvature" now names q; the redundant "with 2<6" and a printed coefficient of 1 were removed.

Checks: all are independent of the solution's formula (numeric arc length, curvature as the rate of turning of T, or direct differentiation of the options). None was changed.

After the edits, `python -m tools.audit gen.curves_length` reported 0 problems for seeds 0-59 (780 items) and 1000-1007 (104 items). `content/bank.db` was not rebuilt, so any bank already built still has the old text and levels.
