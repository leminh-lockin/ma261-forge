# Review of gen/muse_integrals.py

Second review pass, on top of an earlier one whose fixes were already in the file; those are kept below as "Earlier". All 13 families were read in full and one variant of each was worked by hand (values in brackets). In this pass no answer key was wrong, no distractor was also correct, and every distractor value follows from its reason. The fixes concern printing, skipped steps, wording, checks, kinds and levels. Family ids are unchanged.

- `reverse_under_parabola`: fixed. [a=3, y=x²: area 9 in both orders] Bounds printed as √2√y/2 are now √(y/2); the solution says why the positive root is taken; the stem now asks for equality for every continuous f. Earlier: one reason corrected.
- `reverse_exp_square`: solution fixed. [a=2, k=2, c=2: (e⁸-1)/2] The substitution, the key step, was only mentioned; u, du and the new limits are now shown. Earlier: a distractor that did not match its reason was replaced.
- `polar_jacobian_error`: fixed. [R=2, angle π/3, m=1: 4π/3] The integrand x²+y² stood before dA without parentheses. Kind find-error to equivalent and new title, since no faulty work is shown and the old title gave away the trap. Level 3 to 2. Earlier: independent Cartesian check.
- `polar_annulus_reciprocal`: solution fixed. [radii 2 and 4, k=2, angle π/2: π ln 2] The radial integral and its logarithm were not shown. "Annular sector" in the stem; level 4 to 3. Earlier: independent Cartesian check.
- `polar_circle_reconstruct`: fixed. [r=4 sin θ: center (0,2), radius 2, area 4π] The first solution step was not a sentence ("gives r=... becomes ...") and did not show the multiplication by r; disks printed as y²+(x-2)² are now (x-2)²+y²; stem and half-disk reason reworded. Level 4 to 3. Earlier: secondary skill corrected.
- `tetrahedron_equivalent_order`: wording and printing fixed. [intercepts 2, 4, 4: volume 16/3 in both orders] Bounds began with a minus sign (-y/2-z/2+2), now 2-y/2-z/2; the "plane budget" reasons now name the dropped term; stem as in the first family. Level 4 to 3. Earlier: main skill corrected to `triple-order`.
- `cylindrical_tilted_top`: check replaced. [R=3, height x+6: 54π] It used the same cylindrical integral as the solution; it now integrates Cartesian slices. Level 4 to 3.
- `cylindrical_paraboloid_setup`: level 4 to 3; otherwise ok. [z=2x²+2y² up to 8: rim radius 2, volume 16π] Earlier: independent check by horizontal disks.
- `spherical_cone_moment`: check replaced. [R=2, k=2, angle 2π/3: 24π] It repeated the solution's spherical integral; it now uses the cone and cap volume formulas with dV=3Vt²dt. The angular factor is evaluated in the solution. Level 4 to 3. Earlier: missing factor k restored.
- `spherical_cone_setup`: fixed. [R=2, cone angle π/3: 8π/3, also by cylindrical coordinates] The reason for the bound R sin φ was vague and now names the mistake (distance from the z-axis used for ρ); the π-α reason was clarified; the solution now gives the value of tan φ. Kind find-error to equivalent, level 4 to 3. Earlier: independent check from the cone equation.
- `tetrahedron_z_moment`: fixed. [intercepts 3, 2, 4: 4] Two vague reasons now state the actual error (1/3 instead of 1/6; full height for every point); "4/4" is now simplified. Added secondary skill `mass-center`, because the solution uses the centroid. Level 4 to 3.
- `semicircle_reverse_singular`: fixed. [a=3, k=2: 18] The stem printed "1y" when the coefficient is 1. Level 5 to 4: one idea, the choice of slices. Earlier: three distractors or reasons and a skill corrected.
- `spherical_shell_reciprocal`: check replaced as in `spherical_cone_moment`. [radii 2 and 4, k=3, angle 2π/3: 18π] The solution now shows both remaining integrals; "cap" removed, since the angle can exceed π/2.

Levels were set by comparison with similar families in `int_double`, `int_order`, `int_polar` and `int_spherical`.

Left as is: answer options in `polar_annulus_reciprocal` print the natural logarithm as "log", because `gen/core.py` formats them; the solution states the meaning.

Validation of the final file: `python -m tools.audit gen.muse_integrals` on seeds 0-99 and 2000-2099 gave 0 problems (1300 items each). `content/bank.db` was not rebuilt, so these changes are not in it yet.
