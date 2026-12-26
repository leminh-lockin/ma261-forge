# Review of gen/geom_lines_planes.py

One variant of each family was worked by hand (seed in brackets), including the answer and the distractors that carry a value. No answer was wrong. After the edits, `python -m tools.audit gen.geom_lines_planes --seeds 60` gives 15 families, 900 items, 0 problems. Family ids are unchanged.

- `line_coord_plane_pierce` (1): ok. Clarified the sign-error reason, which did not say that the wrong $t$ is used only in the other two coordinates.
- `plane_missing_coord` (1): mathematics ok. Fixed the solution's "2(-4) + -3(4) + 1k" formatting and term order; the "parallel to n" reason now says which component gives the ratio, since one value of k cannot generally make the vectors parallel.
- `equivalent_line_forms` (1): ok, no change.
- `skew_intersect_parallel` (5): answers ok. For identical lines, the "skew" reason blamed a shared parameter, which does not produce that mistake when v2 = 2v1 or -2v1; replaced. Solutions skipped the deciding step: they now show the t-values that disagree (parallel), the two z-values (skew), and that all three equations hold (intersecting). Fixed "-1v" and "1v".
- `distance_point_plane` (1): ok. Removed the repeated "4/3 = 4/3" in the last step.
- `plane_through_line_point` (1): ok. Reworded "reduces to", which also appeared when nothing was reduced.
- `line_of_intersection` (1): ok. Same wording fix for the direction vector.
- `param_line_parallel_plane` (1): ok. One reason used an undefined d; it now quotes the right side of the plane equation.
- `find_error_two_lines` (2): **two correct options** in the same-parameter case. The student also called the lines skew without comparing directions, so the "did not check parallel" option was true as well. The student's work now begins by noting that the directions are not multiples. Options no longer cite step numbers, which would not match in every case.
- `missing_info_plane` (1): ok. Removed a stray full stop inside the quoted condition in the solution.
- `closest_point_on_plane` (1): ok, no change.
- `angle_line_plane` (1): mathematics ok, no change. Weakness left in place: the stem asks for an acute angle, so the two obtuse distractors are easy to eliminate. Dropping "acute" would leave the convention unstated.
- `same_side_of_plane` (7): answers ok. In the opposite-sides case a reason said both values "look positive" even when both are negative; the reasons now follow the actual sign. Replaced vague reasons ("neither or both vanish", "or one lies on the plane") with ones that fit the case.
- `counterexample_space` (0): answers ok. In the perpendicular-planes claim, an option described as parallel to Pi_3 could be Pi_3 itself; now excluded. In the claim about u, the solution said L is parallel to the plane when it may lie in it; corrected.
- `distance_skew_lines` (1): mathematics ok. The main skill was `lines-space`; it is now `line-plane-relations` (intersections, angles and distances), with `lines-space` second. Removed a repeated fraction when the value is already reduced.
