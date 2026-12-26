# Review of gen/muse_line_integrals.py

12 families, ids unchanged. "By hand" gives a variant worked independently of the code.

- `hole_enclosed`: solution gap filled. By hand: ⟨4y,-4x⟩/(x²+y²), R=5, counterclockwise gives F·r' = -4 and -8π. The solution stated F·r' without showing the parametrization; it now shows r(t) and the cancellation of R².
- `hole_not_enclosed`: ok. By hand: ⟨-y,x⟩/(x²+y²) on the circle of radius 2 about (4,0): the disk misses the origin, curl 0, answer 0.
- `annulus_boundary`: mathematics ok, level 4 changed to 3 (constant curl times an area, orientation given). By hand: ⟨-2x+2y,-2x-2y⟩, 2≤r≤3, curl -4, area 5π, answer -20π.
- `flux_not_circulation`: wrong reason fixed. By hand: ⟨3x+2y,-2x+3y⟩, R=5, divergence 6, answer 150π. The distractor 2aπR was explained as "multiplies by the circumference", which would give 4aπR; the real slip is not squaring the radius in the area.
- `ftli_endpoints`: solution gap filled. By hand: f=3x²y-xy²+3x, f(1,1)-f(2,2)=5-22=-17. The potential appeared with no justification; the solution now shows P_y=Q_x and says how f is found.
- `find_k_conservative`: flawed question fixed. With P=axy²+cy and Q=kx²y+..., the answer was k=a, so matching coefficients without differentiating gave the right answer, although one reason said this mistake gives 2a. Now P=ax²y²+cy and Q=kx³y+..., so k=2a/3, and that mistake gives the distractor a. The other distractors are 2a, a/3 and -2a/3, with new reasons. By hand: a=-9 gives 3k=-18, k=-6. The check now uses numeric circulation around rectangles instead of repeating the cross-partial test.
- `rectangle_green`: wording and skill fixed. By hand: ⟨-y²,-3x²⟩ on [0,4]×[0,3], clockwise: the double integral is -144+36=-108, answer 108. "gives the sign -1 times" was poor English, and the evaluation step was missing. Second skill `greens-flux` replaced by `double-rect`, because no flux is computed.
- `semicircle_flux`: main skill and notation fixed. By hand: ⟨2x,5y⟩, R=3 gives 9(2+5)π/2=63π/2; the tangential integral is 0, as its reason says. The solution parametrizes an open curve, so the skills are now `circulation-flux`, `greens-flux` (were `greens-flux`, `work-integrals`). Coefficient "1" before cos²θ and sin²θ removed.
- `parabola_work`: notation fixed, dot product shown. By hand: ⟨-2y,4x⟩ to (2,4): integrand 6t², answer 16; the straight segment gives 8. The solution could print "(1)t^2".
- `curl_zero_not_conservative`: notation, solution and level fixed. By hand: ⟨y,-x⟩/(x²+y²), counterclockwise, gives -2π. An option could print "1\arctan" or "-1\arctan". The solution now shows the common value of P_y and Q_x, and F·r'. Level 5 changed to 4: this is the standard textbook example, not an unfamiliar transfer.
- `circulation_flux_pairing`: level and one reason fixed. By hand: ⟨-y,x⟩ has circulation 2·area and ⟨x,y⟩ has flux 2·area, which leaves only the correct option. Level 4 changed to 2, since it asks for recall of two formulas. One reason spoke of "cross partials" in the flux formula too; reworded. The solution now includes the two sign tests.
- `one_loop_zero`: ambiguous answer fixed. By hand: ⟨0,x²⟩ has zero circulation on a centered circle but 1 around the unit square; ⟨x,y⟩ is a gradient. "F need not be conservative" was an odd answer to "which statement must be true"; it now says the information does not decide it. The solution and check cover both cases, one conservative field and one not. One stem phrase changed from "forced" to "justified".

## Verification

- `.venv/bin/python -m tools.audit gen.muse_line_integrals --seeds 60` after the edits: 12 families, 720 items, 0 problems.
- Two rendered variants of each family were printed and read in full. The audit does not test whether a reason produces its distractor's value; that was checked by hand from the formulas.
- Several checks integrate the original field numerically along the same curve as the solution. They are numeric recomputations, as gen/core.py allows, so they were kept.
- The question bank was not rebuilt, so any existing bank still holds the old text, levels and skills.
