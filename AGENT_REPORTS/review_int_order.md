# Review of gen/int_order.py

Status: reviewed by reading the source and by hand calculation. **No code was run**: Python execution was not approved in the review session, so the edits have not been imported, rendered or audited. Run `python -m tools.audit gen.int_order` before rebuilding the bank.

- `int_order.triangle_reverse_limits`: ok. By hand, a=2, k=3: area 6 in both orders.
- `int_order.impossible_2d_eval`: in the sine variant, the distractor m/(4c) did not follow from its reason (one extra factor of 2 gives m/(2c)); replaced it with m, from omitting the factor 1/c. The solutions jumped from the substitution to the answer in the exponential, sine, cosine and sin(ky)/y variants; added the transformed integral or the evaluated limits. By hand, sqrt(x^3+1) with a=2, m=1: 52/9.
- `int_order.curvilinear_reverse`: with a=1, one exponential and one logarithm distractor had outer limits from 1 to 1, an obvious giveaway; a now starts at 2 in those two variants. By hand, y=x^2 and y=2x: area 4/3 in both orders.
- `int_order.combine_two_to_one`: slope 1 printed as `y=1x`, `x=y/1` or `y=x/1`; fixed the formatting. By hand, slopes 1 and 2, height 2: area 3 in both forms.
- `int_order.split_one_to_two`: slope 1 printed as `y=1x`; fixed the formatting. By hand, x=sqrt(y) with x=3-y/4: area 14/3 in both forms.
- `int_order.recover_reversed_params`: the stem said 0<p<q, which ruled out the swapped (b,q,p) distractor without any work; it now says p>0 and q>0, and the answer is still unique. By hand, slopes 2 and 3, a=2: (3, 1/3, 1/2), area 3 on both sides.
- `int_order.find_error_2d`: the distractor reasons only told the student what to check; each now says why the claim is false. By hand, a=c=1, complement scenario: I=1/3 and J=2/3 for f=1.
- `int_order.fubini_counterexample`: the option "both integrals equal 0" contradicted the stem; replaced it with the false claim that Fubini's Theorem needs a function of one sign, and gave it its own test in `check`. k=1 and k=-1 printed as `1y` and `-1y`; fixed. By hand, k(x-y)/(x+y)^3: k/2 in the order dy dx.
- `int_order.tetrahedron_six_orders`: ok. By hand, intercepts 1, 2, 4: volume 4/3.
- `int_order.wedge_six_orders`: mathematics ok; reworded one ungrammatical hint. By hand, a=1, m=p=2: volume 4/3 in two orders.
- `int_order.solid_projection_match`: four distractor reasons used undefined letters (`y=cx^2`, `z=ky`); they now show the actual equations. By hand, y>=x^2, z<=4-y: xz-shadow 0<=z<=4-x^2.
- `int_order.impossible_3d_eval`: the solution skipped the substitution; added u, du, the new limits and the constant for all four integrands. By hand, e^(z^3) with m=2, k=H=1: (e-1)/3.
- `int_order.triple_recover_bounds`: ok. By hand, a=c=k=2: (2, 4, 1/2).
- `int_order.find_error_3d`: **two correct options** in the "variable outer limits" scenario, because the student's middle limits also contained the innermost variable x, and `check` hid this by forcing that claim to False. Now only the outer limits are wrong, and `check` tests the two claims independently. The solution matches the new scenario, and the distractor reasons say why each claim is false. By hand, checked all four scenarios against all five claims.
- `int_order.triple_split_orders`: **wrong signs** in the pyramid solution: the lower limit -(a - aw/c) printed as `-a - aw/c`; fixed. Also fixed `x/1` in the ridge equation, "horizontal" cross-sections when the axis is x or y, and a stem that did not say D lies below both slanted planes. By hand, checked all six orders for both solids.

Skill ids and levels: all skill ids exist in content/skills.json, and the levels were left unchanged. Family ids are unchanged.
