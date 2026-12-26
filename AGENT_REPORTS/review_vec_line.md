# Review of gen/vec_line.py

15 families, ids unchanged. No answer key was wrong, no distractor was also correct, and every numeric distractor value follows from its mistake. The problems were in reasons, solution steps, wording and levels. The variant worked by hand is in brackets.

- `grad_field_eval`: ok, one reason reworded. [phi=-2x²y+2xz-3y²z at (2,1,-1): (-10,-2,1)] "zero partial derivative, not themselves" was poor English.
- `match_field_description`: reasons fixed. [inward, magnitude 4r: ⟨-4x,-4y⟩] The inverse-square case printed the letter k, which the student never sees, instead of its number; r was used without a definition; ⟨-kx²,-ky²⟩ was said to point into the third quadrant "everywhere", which is false on the axes.
- `level_curve_gradient`: fixed, level 4 to 3 (one idea). [x²-3y²=c: ⟨x,-3y⟩ is half the gradient] Reasons used undefined a and b; the solution said only that the field "matches" and now names the factor 1/2; the hyperbolas now carry c ≠ 0.
- `wire_mass_helix`: solution gap filled. [R=4, rise 3, 0≤t≤π: 5(16π+3π²)=80π+15π²] The antiderivative is now shown; one reason used an undefined R.
- `scalar_line_segment_reverse`: notation fixed. [(-1,-2) to (-7,6), integral -120: 10(-4k-4)=-120, k=2] The solution printed "k·-4 = -8" and "(8)^2"; the endpoint reason now says the integrand was treated as constant.
- `scalar_orientation_reparam`: fixed, level 3 to 2 (one fact). [value 12, reversed at 3 times the speed: 12] The word "positive" in the stem ruled out both negative options without any calculus, so it was removed; reasons used an undefined m and an undefined curve name.
- `scalar_circle_symmetry`: fixed, level 5 to 4 (standard symmetry argument). [x²+4y²+odd term, R=4: 5·64π=320π] Hints called the odd term the "last" or "third" term, but it is often printed second; they now quote it. The R⁴ reason did not explain its value; it now blames the r of the polar area element.
- `work_segment_3d`: solution gap filled. [(1,0,1) to (0,2,2), ⟨y,-3x,2xy⟩: -4/3+4-6=-10/3] F(r(t)) is now shown before the dot product.
- `work_circle_trig`: solution gap filled. [⟨3y,-x⟩, upper half of R=4, counterclockwise: 8π(-1-3)=-32π] The integration of sin² and cos² was skipped.
- `work_find_error`: reasons and solution fixed. [⟨3y,2x⟩ on y=2x², Step 3 wrong: correct value 14/3] Reasons for the wrong options described each error as if it had been made (for example "opposite to the stated path" when Step 1 was right); each now says why that step is correct. The solution never located the error; it now does, and shows the correct integral. The letter a is replaced by its number.
- `work_sign_and_reversal`: wording fixed. [field 2⟨-y,x⟩, clockwise, R=5: W<0] One option read "W<0, because reversing ... keeps the sign", which is not a reason for W<0; "it always satisfies" had no subject; one solution printed the letter k.
- `circ_vs_flux_circle`: reason and solution fixed. [⟨4x-3y,4x+4y⟩, R=3: (63π,72π)] "Sign mistakes occurred" did not say which; it now names the two that give the listed pair. The integrals used are now stated, and "π(9)(4-(-3))" is written 9π(4-(-3)).
- `flux_across_segment`: mathematics ok. [⟨2y,3x²⟩, (0,1) to (3,2): -27+3=-24] One hint used undefined x₁, y₀, y₁.
- `equiv_flux_form`: wording fixed, level 4 to 3 (one comparison of coefficients). [⟨-2x²-3y,xy⟩: G=⟨-xy,-2x²-3y⟩] The reasons use f and g, which the stem did not define. The solution said matching coefficients is required; it is only sufficient, since G is not unique. "For every curve C" now follows the equation it applies to.
- `radial_circ_flux_transfer`: wording fixed, level 5 to 4 (magnitude times circumference). [4⟨-y,x⟩/r: circulation 8πR, flux 0] A hint called the magnitude of F a "speed"; one reason said the numerator was "already normalized".

## Checks

None was changed. All are independent of the solution: central differences, numerical integration (often with another parametrization), or a test of each option's stated property.

## Verification

- `python -m tools.audit gen.vec_line`, seeds 0-119 after the last edit: 15 families, 1800 items, 0 problems.
- Rendered variants of every family were read, and seeds 3-62 were scanned for doubled signs and printed coefficients of 1; none was found.
- This review did not rebuild `content/bank.db`; a bank built before these edits still has the old text and levels.
