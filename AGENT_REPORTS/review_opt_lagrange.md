# Review of gen/opt_lagrange.py

No wrong answer, second correct option, wrong skill id or wrong level was found in the 15 families. One variant of each was worked by hand (values in brackets), and every distractor was derived from its stated reason. The fixes concern reasons that did not give their value, skipped solution steps, undefined symbols and one corrupted formula.

- `linear_on_ellipse`: reason fixed. [2x-3y on x²/36+y²/9=1: max 15] "Forgot the square root when solving for λ" gives 1, not the listed 225; the reason now says the number under the root was reported.
- `linear_on_sphere`: reasons fixed. [-2x+y-2z, radius 2: min at (4/3, -2/3, 4/3)] For a minimum, the unscaled distractor is the negative of the gradient, not the gradient; one reason used undefined a, b, c. A hint now shows the actual radius squared.
- `product_constraint_3d`: solution fixed. [2x+y+4z, xyz=64: 24] It never said why the only candidate is a minimum; that argument is added.
- `divide_by_variable_error`: ok. [4x+y² on x²+y²=16: max 20 at x=2, lost min -16 at (-4,0)]
- `candidate_count`: fixed. [x²y on x²+y²=12: 6; x²y² on x²+4y²=4: 8] In the x²y² case "kept only positive roots" gives 3 points, not the listed 2, so the distractor is now 3. In the x²y case the reasons for 2 and 3 described the same mistake and are now distinct. The reason for 5 is clearer, the λ values are shown, and the statement now defines g and says "for some real number λ".
- `geometric_tangency`: wording fixed. [-3x-2y on x²+y²=13 at (-3,-2): gradients ⟨-3,-2⟩ and ⟨-6,-4⟩] The options used an undefined c, replaced by the number; the reason about a tangent gradient now refers to the constraint curve; "kisses" removed.
- `min_no_max`: reasons fixed. [3x+4y on xy=4: minimum only] In the ellipse case the reasons spoke of end behavior and unboundedness, which a closed curve does not have; they now cite the Extreme Value Theorem. The other reasons now say which extreme fails and why. Equal coefficients are now called a circle.
- `reverse_parameter`: ok. [kx+4y on 2x²+y²=19 at (3,1): k=24]
- `invalid_singular_constraint`: answer wording fixed. [-x-3y² on y²=4x³: max at (0,0)] The correct option said the extremum is attained *because* ∇g=0, which is false logic; it now says the Lagrange equations miss the point because ∇g=0. Forms such as √1 t³ are simplified.
- `closed_disk_multitopic`: hints fixed. [x²+16x+y²-12y+3, radius 12: 387-97=290] The hints used an undefined R; the number is now shown.
- `box_in_ellipsoid`: solution fixed. [semi-axes 3, 2, 3, full box: 16√3] The key step V=2λx²/a²=2λy²/b²=2λz²/c² and the final substitution were skipped and are now shown.
- `equivalent_scaling`: corrupted text fixed. [constraint times 5: λ₀/5] A missing raw-string prefix turned `\nabla g` into a line break followed by "abla g" in one reason.
- `missing_info_sign_lambda`: solution fixed. [P₀=(-2,3), λ=-3: not enough information] The claim that adding a cube to a function gives "neither" is not true for every function; the solution now gives three explicit functions that fit the data. "Points inward from the circle" and a printed coefficient of 1 were corrected.
- `sensitivity_multiplier`: solution fixed. [4x-3y, c=4: 5/4; 8x-6y=c, c=10: 1/5] The minimum version used m'(c)=λ without justification; the chain rule argument is added. The maximum version now says why λ>0.
- `two_constraints_3d`: ok, two reasons now show the actual radius instead of an undefined R. [-7x-11y-z, radius 2, plane 2x-y+z=-2: 28]

Checks: all use a method different from the solution (elimination, parametrization, completing the square, implicit differentiation or explicit example functions). None was changed.
