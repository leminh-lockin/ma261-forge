# Review of gen/vec_conservative.py

No wrong answer and no second correct option was found in the 15 families. The fixes concern one correct option with faulty logic, one case that could never be generated, reasons that did not give their value, skipped solution steps, one skill id and printing. One variant of each family was worked by hand from parameters the generator allows (values in brackets).

- `find_param_2d`: printing fixed. [2xy³ and kx²y²: 6=2k, k=3; distractors -3, 4/3, 2, 1] The solution could print "= 1k"; it now prints "= k".
- `test_field_choice`: reasons fixed. [f=2xy+y²+2x: g=x²+2xy+2y] "The minus sign on the exponential term" was false when the coefficient was negative; the x²/xy reason blamed a factor 2 that xy does not have; "adding x-terms breaks the test" was too broad. The mixed chain-rule and linear-term reasons now state the coefficients. "sin(1y)" no longer appears.
- `potential_2d`: ok. [x²y+2xy²+x²+y²+3]
- `potential_find_error`: idea fixed. [F=⟨2y²+2x, 4xy+2y⟩: 2xy²+x²+y²] It said all single-variable terms come from h(y); only the pure y-terms do.
- `ftli_ugly_path_2d`: solution fixed. [x²y+xy+x²+y² from (1,1) to (2,-1): -1-4=-5] The potential was stated without being found; that step is added.
- `ftli_path_equiv`: ok, one reason reworded. [A(1,2) to B(3,-1): endpoints checked for all five curves]
- `path_algebra`: statement and reason fixed. [4, 3, 5 with the second curve reversed, Γ from last point to first: -(4-3+5)=-6] C₁, C₂, C₃ were used without being introduced. When Γ runs backwards, "added without flipping signs" gives 12, not the listed -12; the reason now covers that case.
- `potential_3d`: ok. [x²y+xz²+yz+z²+2]
- `find_param_3d`: secondary skill fixed. [4xy+...+3z²: (a,b)=(2,6)] It was tagged `curl` (lesson 30), but it only uses cross partials from lesson 28; now `higher-partials`, as in the 2D family.
- `ftli_ugly_path_3d`: solution fixed. [xyz+x²+yz+z² from (1,1,1) to (1,2,2): 13-4=9] It only told the student to verify the test and find a potential; both are now carried out.
- `noncons_missing_info`: ok. [⟨x+2y, x+y⟩ from (0,0) to (2,2): 10 on the segment, 8 on the L-path]
- `vortex_hole`: correct option, reason and solution fixed. [c=1, radius 2, counterclockwise: 2π] The correct option said F is not conservative *because* D has a hole, which is false logic (`domain_topology` shows the opposite). It now concludes this from the nonzero circulation. The radius reason now produces its value, and the solution shows the parametrization.
- `closed_loop_split`: solution fixed. [kx in the second component, k=2, radius 3, clockwise: -18π] The integrand F₂·r' and its integral were skipped; both are now shown, along with g_x - f_y.
- `radial_work_3d`: generation bug and printing fixed. [k=6, p=3, distances 1 to 3: -2+6=4; distractors -4, 8/3, -16/3, -2] For p=3 two distractors were always equal, so the inverse-square field was always rejected. It now has a different distractor (radial component subtracted without integrating). The reason about the exponent is clearer, **r** is defined, and coefficients no longer print as "1 r" or "-1 r".
- `domain_topology`: solution, hint and printing fixed. [c=2, P=(1,0): vortex circulation 4π, so not conservative] The circulation now states its counterclockwise direction, the undefined r is replaced by the actual potentials, coefficients of ln are reduced, and a hint that gave away the answer is replaced.

Check: after the edits, `python -m tools.audit gen.vec_conservative` on seeds 0-119 gave 15 families, 1800 items, 0 problems. The review was done from the source; rendered questions were not read, because printing them needed a permission that was not available.
