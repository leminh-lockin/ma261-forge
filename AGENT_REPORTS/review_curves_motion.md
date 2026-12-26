# Review of gen/curves_motion.py

17 families read in full; at least one variant of each worked by hand. No wrong answer key was found and no distractor was also correct. Family ids are unchanged; one level changed (`constant_speed_facts`).

- `parametric_tangent_slope`: changed. The sign distractor's reason only restated "opposite sign"; it now names the mistake (derivative of cosine, or a lost minus sign).
- `parametric_orientation`: ok.
- `parametric_second_deriv`: ok.
- `vector_limit`: changed. The "sign error in factoring" distractor had a value that this mistake does not give when a is not 0 (b - a instead of a - b); value and reason now agree. The solution now justifies the sine limit with sin(w)/w -> 1.
- `curve_on_surface`: changed. Reasons used a, b, c, d and omega, which the student never sees; they now use the actual numbers. The meaningless "fixed ellipsoid distance" reason was replaced by a real argument.
- `intersection_curve`: changed. The reason for the wrong-constant distractor was unclear and was reworded.
- `tangent_line_curve`: ok.
- `cross_product_deriv`: ok.
- `vector_deriv_find_error`: changed. The question said an error exists, which gave away the option "every step is valid"; it now asks which statement about the work is correct. The integral variant now assumes a continuous second derivative, one reason uses the vector name of the question, and two phrases were corrected ("minus error", the backwards Fundamental Theorem option).
- `speed_rate_vs_accel`: changed. The last step quoted the formula and could print "18/11 = 18/11"; it now derives the formula from v.v.
- `collide_vs_cross`: changed. The solution now shows the x- and y-equations being solved; reasons no longer use the undefined parameter s for a time.
- `constant_speed_facts`: changed. The idea said acceleration on a sphere always points to the center, which is false when the speed varies; it now says this of the radial component only. Level 4 -> 3, since it takes one or two differentiations of a dot product.
- `motion_counterexample`: changed. v and a are now defined in the question; reasons use the curve's own name and actual numbers instead of an undefined c; "cannot counterexample" was corrected; the idea now allows zero acceleration.
- `ivp_position`: changed. The reason "drops the initial velocity" did not give the listed value when the initial time is 1; it now says v(t0) = 0 was used, which does.
- `projectile_target_speed`: changed. Added that y points up and distances are in feet. The highest-point reason now shows how its value arises and says the target is not the peak.
- `projectile_missing_info`: changed. The horizontal-launch question now says the height is above level ground, without "unknown positive ... > 0". Its check used a constant list for the flight time, so it could not fail; it now steps each launch to the ground.
- `central_force_plane`: changed. Reasons for the three non-sign distractors now say which wrong normal or right-hand side was used.

Validation: `python -m tools.audit gen.curves_motion --seeds 200`, on seeds 0-199 and again on 200-399 after the final edits: 17 families, 3400 items each run, 0 problems. The bank (`content/bank.db`) was not rebuilt, so these fixes are not in it yet.
