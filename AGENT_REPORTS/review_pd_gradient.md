# Review of gen/pd_gradient.py

No wrong answer key, second correct option, or wrong skill id was found in the 16 families, and no level was changed. One variant of each was worked by hand (values in brackets), and every distractor formula was compared with its stated reason. The most serious fixes are in `local_vs_finite_step`, `directional_missing_info` and `tangent_plane_equivalent`.

- `steepest_descent_unit`: ok. [∇f(1,-1)=(-15, 8): (15/17, -8/17)]
- `recover_from_directional`: solution fixed. [D=-2 along (4,-3), 10 along (4,3): (5, 10)] The system was "solved" in one unexplained line; the elimination or substitution is now shown.
- `level_curve_normal_concept`: small fix. [f=-2xy-x-2y at (2,-1): level 4, ∇f=(1,-6)] The solution used u without defining it.
- `local_vs_finite_step`: fixed. [|∇f|=13, step 1: 13a-26a² gives -13 at Q] The solution claimed one example refutes all four wrong claims, but it says nothing about other directions; a second example, 13a+26b², now does that. The key said "f(Q) can be smaller" under "must be true"; it now says the sign of the change is not determined, and the check tests both outcomes. The domain is now stated to contain Q; "P+1u" and "/1" are no longer printed; "pressure across a plane" reworded.
- `directional_3d_compute`: solution fixed. [∇f=(-17,-7,-2), v=(3,-6,-2): -5/7] The partial derivatives and the dot product were skipped; both are now shown.
- `direction_no_change`: fixed. [∇f(2,-1)=(-12,-5): (5/13, -12/13)] The general gradient is now shown; "in which the directional derivative" corrected; one reason said "along the gradient" although the vector can point opposite to it, now "parallel to the gradient".
- `directional_missing_info`: fixed. [∇f=(-4,3), u=(12/13, 5/13): -33/13; counterexample gives -4857/2197] The solution and idea said the formula "requires" differentiability, but it is sufficient, not necessary; now "guaranteed when". The value is now computed, the counterexample's value at the point is clear, and "coordinate axes" became the lines through the point.
- `directional_angle_range`: wording fixed. [∇f=(6,8): range [-10, 10], so -11 cannot occur] "Which statement is impossible" is now "is false".
- `tangent_plane_parallel`: solution fixed. [z=-2x²-4x-2y²+2y-1, plane 8x-12y-2z=-7: (-2, 2, -5)] The two equations solved for x and y are now written out.
- `tangent_plane_implicit_eq`: ok. [-2xy+xz-2yz=-3 at (1,1,1): x+4y+z=6]
- `normal_line_intersect`: solution fixed. [z=-x²+xy-2y² at (-2,2,-16), x=0: (0, -4/3, -49/3)] The normal was stated without derivation; F and ∇F are now shown.
- `tangent_plane_equivalent`: fixed. [z=-2x²+y²+2 at (1,1,1): spanned by (1,0,-4), (0,1,2)] The solution printed "--4" for negative slopes (22 of seeds 0-59). In the spanning version, two distractors always described the same plane; one now swaps run and rise. In the normal version this could also happen (z=xy at (1,2,2)); the generator now rejects any variant with two options giving the same plane.
- `linear_approx_estimate`: small fix. [xe^y at (3,0), f(2.98, 0.02): 76/25] A reason used dz where the function is f; now df.
- `differential_max_error`: fixed. [ρ=M/s³, 1% and 1.5%: 5.5] The variables were never defined and now are. The example "5 for 5%" could be the actual answer and was removed. The solution now says when the bound is reached and no longer prints coefficients or powers of 1. The subtraction reason was rewritten.
- `linear_approx_concavity`: fixed. [-x²+x+2y²-3y-2 at (1,1): remainder -(x-1)²+2(y-1)², mixed] The solution used a and b without defining them. The idea was false for quadratics with an xy-term; it is now restricted to those without one.
- `intersection_curve_tangent`: fixed. [z=-2x²+2y²-2 and 2x²+2y²+2z²=12 at (1,-1,-2): (7/8, -9/8, 1)] Smoothness is now claimed only near P; both gradients are shown; two reasons now say how their vector is produced.

Checks: all recompute the answer by a different route or test each option. `recover_from_directional` is the weakest, since it solves the same linear system by normal equations, but the system is built from a gradient chosen beforehand, so it is a real inverse test. Only the check of `local_vs_finite_step` and the plane data used by `tangent_plane_equivalent` were changed.

After the edits, `python -m tools.audit gen.pd_gradient` reported 0 problems for seeds 0-59 (960 items) and 1000-1007 (128 items). `content/bank.db` was not rebuilt, so any bank already built still has the old text. Some seeds of `tangent_plane_equivalent` now give a different question.
