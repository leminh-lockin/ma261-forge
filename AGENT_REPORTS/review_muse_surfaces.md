# Review of gen/muse_surfaces.py

Second pass over all 14 families; the first pass is in git at `bacf906`. No wrong answer, second correct option or wrong skill id was found. One variant of each family was worked by hand (in brackets). After the edits, `python -m tools.audit gen.muse_surfaces` on seeds 0 to 59 gives 840 items, 0 problems. Family ids are unchanged.

- `muse_surfaces.close_hemisphere`: ok. [F=⟨x, 2y, -z+3⟩, R=2: 32π/3 + 12π = 68π/3]
- `muse_surfaces.swap_cap_divergence_free`: reason fixed. [c=2, R=3: 18π] The value cπR√(R²+h²) comes from the area of a cone, but the reason called it a "slanted surface area" even when the cap is a paraboloid or quartic; it now names the cone area and the numbers used.
- `muse_surfaces.stokes_clockwise`: title fixed. [a=2, R=3, clockwise: -36π] The title said "Clockwise circulation" although about half the variants are counterclockwise; it is now "Circulation direction in Stokes' theorem".
- `muse_surfaces.inverse_square_enclosing`: solution and one reason fixed. [k=-2, origin inside: -8π; origin outside: 0] Zero divergence was only asserted; the computation is now shown. For the origin outside, the reason for πk did not explain the missing factor 4.
- `muse_surfaces.cylinder_side_close`: ok. [F=⟨x, 2y, z+3⟩, R=2, h=3: 48π - 24π + 12π = 36π]
- `muse_surfaces.curl_flux_cap_swap`: ok. [a=-1, b=2, c=3, R=2: curl ⟨-2, -3, -2⟩, flux -8π]
- `muse_surfaces.tilted_disk_constant_field`: check replaced. [F=⟨1, -1, 3⟩, n=⟨1, 2, 2⟩, R=3: (5/3)·9π = 15π] The check integrated the same F·n over the disk as the solution; it is now the boundary line integral of the vector potential (F×r)/2.
- `muse_surfaces.shell_boundary_orientation`: level and one reason fixed. [divergence 2, radii 1 and 2: 56π/3] Level 4 to 3: one theorem, constant divergence, and the stem already gives the inner normal. The surface-area reason now says "difference of the two sphere areas", which is what gives its value.
- `muse_surfaces.graph_flux_slopes`: reason fixed. [F=⟨2, 1, 3⟩, z=x-2y+x²+y², R=2: 3·4π = 12π] The "area-stretch" reason did not say that the constant used is the stretch at the origin only; it now gives that factor.
- `muse_surfaces.vortex_circulation_singularity`: solution fixed. [k=3: 6π around the axis, 0 away from it] Zero curl was only asserted and is now computed; the parametrization and its range are stated; "1 dt" and "-1 dt" no longer appear.
- `muse_surfaces.theorem_valid_application`: stem fixed. [a=2, R=3: claim 1 gives 72π on both sides; the others compare 8π with 0, 18π with 0, -72π with 72π, and 0 with 36π] The opening was poor English ("the fields use the coefficient 1 and a sphere") and was rewritten.
- `muse_surfaces.determined_by_closing`: ok. [m=2, R=3: upper hemisphere 18π, lower -18π, sphere 0; F=⟨0, 0, 2⟩ refutes the last two options]
- `muse_surfaces.annulus_inner_boundary`: solution fixed. [a=1, radii 1 and 2: 6π - 8π = -2π] The outer circulation was given without a reason; the solution now cites Stokes' theorem on the full disk.
- `muse_surfaces.counterexample_curl_zero`: solution fixed. [k=2: 4π] The parametrization is now stated, and "1 dt" no longer appears.
