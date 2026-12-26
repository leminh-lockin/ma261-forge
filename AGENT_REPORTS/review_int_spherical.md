- `int_spherical.point_to_spherical`: mathematics ok; the solution went from `\tan\theta` to `\theta` without naming the quadrant, which is the key step, so it now says "second" or "third quadrant".
- `int_spherical.plane_z_equation`: ok
- `int_spherical.com_symmetry_concept`: mathematics ok; reworded the clumsy stem "A solid region is the solid cube ..." to "Consider the solid cube ...".
- `int_spherical.phi_cone_region`: ok
- `int_spherical.ice_cream_cone_integral`: when the coefficient was 1 the integrand printed as `x^2+y^2+z^2\,dV` without parentheses; parentheses added.
- `int_spherical.triple_tetrahedron`: the solution said "step by step yields" and skipped all the integration, and one distractor reason used `abc` (undefined for the student) and "1 times the volume"; the inner, middle and outer results are now shown and the reason gives the actual volume.
- `int_spherical.variable_density_mass`: values ok; the reason for the angular distractor only said "wrong angular limits"; it now names the exact `\varphi` mistake that gives that value for each region.
- `int_spherical.convert_to_spherical`: ok
- `int_spherical.shifted_sphere_volume`: the reason for the `\frac23\theta_{\max}a^3` distractor called it a "full spherical sector", but the value is the ball (or the stated portion of it) with the cone ignored; reason corrected.
- `int_spherical.triple_find_error`: diagnosis ok; the solution only restated the answer, so it now derives the bounds of the solid and shows a correct setup to compare with the student's.
- `int_spherical.triple_shadow_concept`: mathematics ok; fixed "the shadow is The disk", the plane name "`yx`-plane", and `x = (y^2+z^2)` with needless parentheses.
- `int_spherical.plane_in_cone_spherical`: ok
- `int_spherical.hemisphere_centroid_z`: values ok; the solution stated `M` and `M_{xy}` without any integrals, so it now shows the separated integrals and the value of each factor.
- `int_spherical.reverse_cone_angle`: ok
- `int_spherical.missing_info_com`: answer ok; the last step was broken English ("Because ..., Only the ratio b/a.") and claimed without support that `\bar z` varies with the ratio; it now gives the two limiting values `I_1/I_0` and `J_1/J_0`, and the stem "A solid E is the solid box" was reworded.
- `int_spherical.unfamiliar_radial_transform`: values ok; exponential options printed as `-C(1-e^n)`, the solution printed `1\rho^2`, the angular limits were missing, the angular distractor reason was vague, and options showed `\log` while the solution used `\ln`; all fixed, with a stem note that `\log` in the choices means `\ln`.

Hand check: at least one variant of every family was worked by hand and agreed with the stored answer. Skill ids and levels are appropriate and unchanged, as are the family ids and the `check` code.

Audit after the edits: `python -m tools.audit gen.int_spherical --seeds 40` gave 640 items and 0 problems; `--seeds 8 --start 1000` (exam seeds) gave 128 items and 0 problems.

Note: `content/bank.db` was not rebuilt, so it still holds the old text until `tools.build_bank` runs.
