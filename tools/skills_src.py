"""Source of content/skills.json. Run: python -m tools.skills_src
Row: id | lesson | section | name | prerequisites | key relation | explanation | common trap"""
import json, pathlib
AREAS = [("Prerequisites", 0, 0), ("Space geometry", 1, 4), ("Curves and motion", 5, 8), ("Partial derivatives", 9, 14), ("Optimization", 15, 17),
         ("Multiple integrals", 18, 24), ("Vector fields and line integrals", 25, 30), ("Surfaces and big theorems", 31, 37)]
ROWS = r"""
pre-algebra|0||Algebra and completing the square||$x^2+bx=(x+\tfrac b2)^2-\tfrac{b^2}4$|Rewriting expressions cleanly is what lets you recognise spheres, quadrics and integrable forms.|Dropping the subtracted constant after completing the square.
pre-trig|0||Trig identities and exact values||$\sin^2t=\tfrac{1-\cos2t}2$|Polar, cylindrical and spherical integrals reduce to a handful of identities and exact values.|Integrating $\sin^2 t$ as if it were $\sin t$.
pre-integration|0||Single-variable integration|pre-trig|$\int f(g(x))g'(x)\,dx=\int f(u)\,du$|Every multiple integral ends as a chain of single integrals, so substitution and parts must be automatic.|Forgetting to change the limits after a substitution.
parametric-2d|2|12.1|Parametric equations in the plane|pre-trig|$\frac{dy}{dx}=\frac{y'(t)}{x'(t)}$|A parameter tells you where you are on a curve and in which direction you travel.|Eliminating the parameter and losing the direction or the range.
vector-ops|1|13.1-13.2|Vectors, length and unit vectors|pre-algebra|$\lVert\mathbf v\rVert=\sqrt{v_1^2+v_2^2+v_3^2}$|A vector is a length and a direction. Dividing by the length isolates the direction.|Using a direction vector as if it were already a unit vector.
spheres-space|1|13.2|Points, distance and spheres in space|pre-algebra|$(x-a)^2+(y-b)^2+(z-c)^2=r^2$|Completing the square turns a quadratic equation into a centre and a radius.|Reading the centre with the wrong signs.
dot-product|1|13.3|Dot product and angles|vector-ops|$\mathbf u\cdot\mathbf v=\lVert\mathbf u\rVert\lVert\mathbf v\rVert\cos\theta$|The dot product measures how much two vectors point the same way. Its sign tells acute, right or obtuse.|Treating the result as a vector.
projection|1|13.3|Projections, components and work|dot-product|$\operatorname{proj}_{\mathbf u}\mathbf v=\frac{\mathbf v\cdot\mathbf u}{\mathbf u\cdot\mathbf u}\mathbf u$|A projection is the shadow of one vector on the line of another.|Dividing by the length instead of the length squared.
cross-product|1|13.4|Cross product, area and torque|dot-product|$\lVert\mathbf u\times\mathbf v\rVert=\lVert\mathbf u\rVert\lVert\mathbf v\rVert\sin\theta$|The cross product is perpendicular to both vectors and its length is a parallelogram area.|The sign of the middle component, or reversing the order.
lines-space|2|13.5|Lines in space|vector-ops|$\mathbf r(t)=\mathbf r_0+t\mathbf v$|A line needs one point and one direction. Two lines may intersect, be parallel or be skew.|Using the same parameter for two different lines when looking for an intersection.
planes|3|13.5|Planes and their normals|cross-product|$\mathbf n\cdot(\mathbf r-\mathbf r_0)=0$|A plane needs one point and one normal vector. The normal holds the coefficients.|Using a vector inside the plane as the normal.
line-plane-relations|3|13.5|Intersections, angles and distances|lines-space,planes|$d=\frac{|ax_0+by_0+cz_0-d_0|}{\sqrt{a^2+b^2+c^2}}$|Translate the geometric relation into a condition on direction and normal vectors.|A line is parallel to a plane when its direction is perpendicular to the normal.
cylinders-traces|3|13.6|Cylinders and traces|pre-algebra||Fix one variable to see a slice. A missing variable means the surface extends along that axis.|Calling $x^2+y^2=4$ a circle when it lives in space.
quadrics|4|13.6|Quadric surfaces|cylinders-traces|$\frac{x^2}{a^2}+\frac{y^2}{b^2}-\frac{z^2}{c^2}=1$|Signs and the right-hand side decide the type. Traces confirm it.|Mixing up one-sheet and two-sheet hyperboloids.
vector-functions|5|14.1|Curves as vector functions|parametric-2d,lines-space|$\mathbf r(t)=\langle x(t),y(t),z(t)\rangle$|Each component is an ordinary function. Relations between the components reveal the surface holding the curve.|Ignoring the domain of one component.
vector-derivatives|6|14.2|Derivatives and integrals of vector functions|vector-functions,pre-integration|$\frac{d}{dt}(\mathbf u\cdot\mathbf v)=\mathbf u'\cdot\mathbf v+\mathbf u\cdot\mathbf v'$|Differentiate and integrate one component at a time. The derivative points along the tangent.|Swapping the order in the cross product rule.
motion|6|14.3|Velocity, speed and acceleration|vector-derivatives|$\mathbf v=\mathbf r',\ \mathbf a=\mathbf v'$|Speed is the length of velocity. Constant speed makes acceleration perpendicular to velocity.|Confusing speed with velocity, or $\lVert\mathbf v\rVert'$ with $\lVert\mathbf a\rVert$.
projectiles|7|14.3|Projectile motion and initial value problems|motion|$\mathbf r=\mathbf r_0+\mathbf v_0t+\tfrac12\mathbf at^2$|Integrate acceleration twice and fix each constant with an initial condition.|Applying the initial position to the velocity constant.
arc-length|8|14.4|Arc length|motion|$L=\int_a^b\lVert\mathbf r'(t)\rVert\,dt$|Add up speed over time. Perfect squares under the root are usually planned.|Integrating the vector, not its length.
arc-parameter|8|14.4|Arc length as a parameter|arc-length|$s(t)=\int_a^t\lVert\mathbf r'(u)\rVert\,du$|A curve is parametrised by arc length exactly when its speed is 1.|Assuming any constant speed is enough.
curvature|8|14.5|Unit tangent and curvature|motion,cross-product|$\kappa=\frac{\lVert\mathbf v\times\mathbf a\rVert}{\lVert\mathbf v\rVert^3}$|Curvature measures how fast the direction turns per unit of length. It ignores speed.|Using $\lVert\mathbf T'\rVert$ without dividing by speed.
domains-levels|9|15.1|Domains, graphs and level curves|cylinders-traces|$f(x,y)=c$|A level curve collects all inputs with the same output. Close curves mean steep change.|Forgetting the strict inequality for a logarithm or a denominator.
level-surfaces|9|15.1|Functions of three variables and level surfaces|domains-levels,quadrics|$f(x,y,z)=c$|The level sets of a three-variable function are surfaces, often quadrics.|Confusing the graph of $f(x,y)$ with a level surface.
limits-2d|10|15.2|Limits in two variables|domains-levels||A limit must agree along every path. Two different path limits prove it fails.|Checking only straight lines and declaring that the limit exists.
continuity-2d|10|15.2|Continuity in two variables|limits-2d|$\lim_{(x,y)\to(a,b)}f=f(a,b)$|A function is continuous when its limit equals its value. Compositions of continuous functions are continuous.|Assuming a formula can always be repaired at a bad point.
partials|11|15.3|Partial derivatives|domains-levels|$f_x=\lim_{h\to0}\frac{f(x+h,y)-f(x,y)}h$|Hold the other variables fixed and differentiate as usual.|Treating a held variable as if it also changed.
higher-partials|11|15.3|Higher partials and mixed derivatives|partials|$f_{xy}=f_{yx}$ when continuous|Mixed partials agree for smooth functions, which can make one order much easier.|Reading $f_{xy}$ in the wrong order when continuity fails.
differentiability|11|15.3|Differentiability|partials,continuity-2d||Continuous partials guarantee differentiability. Partials that merely exist do not.|Concluding continuity from the existence of partial derivatives.
chain-rule|12|15.4|The chain rule|partials|$\frac{dz}{dt}=z_xx'+z_yy'$|Follow every path from the output to the variable and add the products.|Leaving out one branch of the tree.
implicit-diff|12|15.4|Implicit differentiation|chain-rule|$\frac{dy}{dx}=-\frac{F_x}{F_y}$|On a level set the function does not change, and this fixes the slope.|Losing the minus sign or inverting the fraction.
gradient|13|15.5|The gradient|partials,dot-product|$\nabla f=\langle f_x,f_y\rangle$|The gradient points toward steepest increase and is perpendicular to level sets.|Thinking the gradient is tangent to the level curve.
directional|13|15.5|Directional derivatives|gradient|$D_{\mathbf u}f=\nabla f\cdot\mathbf u$|The rate of change in a direction is the component of the gradient along it.|Not normalising the direction.
tangent-planes|14|15.6|Tangent planes and normal lines|gradient,planes|$\nabla F(P)\cdot(\mathbf r-P)=0$|For $F=c$ the gradient is the normal. For $z=f$ the normal is $\langle f_x,f_y,-1\rangle$.|Not evaluating the derivatives at the point.
linear-approx|14|15.6|Linear approximation and differentials|tangent-planes|$f\approx f(a,b)+f_x\,\Delta x+f_y\,\Delta y$|Near a point the tangent plane replaces the surface.|Evaluating the partials at the new point.
critical-points|15|15.7|Critical points|gradient|$\nabla f=\mathbf 0$|Local extrema occur only where the gradient vanishes or fails to exist.|Cancelling a variable factor and losing solutions.
second-derivative-test|15|15.7|The second derivative test|critical-points,higher-partials|$D=f_{xx}f_{yy}-f_{xy}^2$|$D>0$ gives an extremum and $f_{xx}$ gives its type; $D<0$ gives a saddle.|Drawing a conclusion when $D=0$.
absolute-extrema|16|15.7|Absolute extrema on closed regions|critical-points||Compare interior critical points, boundary critical points and corners.|Keeping critical points that lie outside the region.
applied-optimization|16|15.7|Applied optimization and closest points|critical-points||Reduce to two free variables with the constraint. Minimise squared distance, not distance.|Reporting the squared distance as the distance.
lagrange|17|15.8|Lagrange multipliers|gradient,absolute-extrema|$\nabla f=\lambda\nabla g$|At a constrained extremum the level set of $f$ is tangent to the constraint.|Dividing by a variable that may be zero.
double-rect|18|16.1|Double integrals over rectangles|pre-integration|$\iint_Rf\,dA=\int_a^b\!\int_c^df\,dy\,dx$|Integrate in either order over a rectangle and choose the easier one.|Splitting a product when the function does not separate.
average-value|18|16.1|Average value|double-rect|$\bar f=\frac1{\text{area}}\iint_Rf\,dA$|The average is the integral divided by the size of the region.|Forgetting to divide.
double-general|19|16.2|Double integrals over general regions|double-rect|$\int_a^b\!\int_{g(x)}^{h(x)}f\,dy\,dx$|The inner limits follow the curves and the outer limits are constants.|Placing variables in the outer limits.
order-reversal|19|16.2|Reversing the order of integration|double-general||Sketch the region, then describe it with slices in the other direction.|Just swapping the limits without redrawing the region.
volume-between|19|16.2|Volumes between surfaces|double-general|$V=\iint_R(\text{top}-\text{bottom})\,dA$|Integrate the height over the shadow of the solid.|Choosing the wrong top surface.
polar-integrals|20|16.3|Double integrals in polar coordinates|double-general,pre-trig|$dA=r\,dr\,d\theta$|Circular regions and $x^2+y^2$ call for polar coordinates.|Forgetting the extra $r$.
triple-integrals|21|16.4|Triple integrals|double-general,quadrics|$\iiint_Df\,dV$|Choose an inner variable, project the solid along it, then describe the shadow.|Using the projection of the wrong direction.
triple-order|21|16.4|Changing the order in triple integrals|triple-integrals,order-reversal||All six orders describe the same solid. Translate the bounds into inequalities first.|Keeping an old bound that depends on a variable already integrated.
cylindrical|22|16.5|Cylindrical coordinates|triple-integrals,polar-integrals|$dV=r\,dz\,dr\,d\theta$|Use polar coordinates in the shadow and keep $z$.|Forgetting to convert the surfaces to $r$.
spherical|23|16.5|Spherical coordinates|cylindrical|$dV=\rho^2\sin\varphi\,d\rho\,d\varphi\,d\theta$|Cones and spheres become constant bounds.|Measuring $\varphi$ from the $xy$-plane instead of the $z$-axis.
mass-center|24|16.6|Mass and centre of mass|triple-integrals,polar-integrals|$\bar x=\frac1m\iint_Rx\rho\,dA$|Weight each point by density. Symmetry can remove an integral.|Dividing the moment by area instead of mass.
vector-fields|25|17.1|Vector fields and gradient fields|gradient|$\mathbf F=\nabla\varphi$|A field attaches a vector to each point. Test a few points to match a picture.|Judging a field by one point only.
scalar-line|26|17.2|Scalar line integrals|arc-length|$\int_Cf\,ds=\int_a^bf(\mathbf r)\lVert\mathbf r'\rVert\,dt$|Add up values along a curve weighted by length. Direction does not matter.|Leaving out the speed factor.
work-integrals|27|17.2|Line integrals of vector fields and work|scalar-line,vector-fields|$\int_C\mathbf F\cdot d\mathbf r=\int_a^b\mathbf F(\mathbf r)\cdot\mathbf r'\,dt$|Only the part of the field along the motion contributes. Reversing the path flips the sign.|Not substituting the curve into the field.
circulation-flux|27|17.2|Circulation and flux across plane curves|work-integrals|$\int_C\mathbf F\cdot\mathbf n\,ds=\int_Cf\,dy-g\,dx$|Circulation measures flow along a curve and flux measures flow across it.|Mixing up the two integrands.
conservative-test|28|17.3|Testing for conservative fields|vector-fields,higher-partials|$f_y=g_x$|On a domain without holes, equal cross partials mean conservative.|Ignoring a hole in the domain.
potentials|28|17.3|Finding potential functions|conservative-test,pre-integration|$\nabla\varphi=\mathbf F$|Integrate one component, then recover the missing function of the other variables.|Adding all partial integrals and counting shared terms twice.
ftli|28|17.3|Fundamental theorem for line integrals|potentials,work-integrals|$\int_C\nabla\varphi\cdot d\mathbf r=\varphi(B)-\varphi(A)$|For a conservative field only the endpoints matter.|Using it for a field that is not conservative.
greens-circulation|29|17.4|Green's theorem, circulation form|double-general,work-integrals|$\oint_C\mathbf F\cdot d\mathbf r=\iint_R(g_x-f_y)\,dA$|Total rotation inside equals circulation around the boundary.|Using it with a clockwise curve and keeping the sign.
greens-flux|29|17.4|Green's theorem, flux form and area|greens-circulation,circulation-flux|$\oint_C\mathbf F\cdot\mathbf n\,ds=\iint_R(f_x+g_y)\,dA$|Total expansion inside equals outward flux across the boundary.|Using the curl integrand for flux.
divergence|30|17.5|Divergence|partials,vector-fields|$\nabla\cdot\mathbf F=f_x+g_y+h_z$|Divergence is a scalar measuring outflow per unit volume.|Writing it as a vector.
curl|30|17.5|Curl|cross-product,vector-fields,partials|$\nabla\times\mathbf F$|Curl is a vector giving the axis and strength of local rotation.|The sign of the middle component.
curl-div-identities|30|17.5|Identities of curl and divergence|divergence,curl,conservative-test|$\nabla\times\nabla\varphi=\mathbf 0,\ \nabla\cdot(\nabla\times\mathbf F)=0$|Zero curl implies conservative only on suitable domains. Nonzero divergence means a field is not a curl.|Mixing up which combinations are defined.
surface-param|31|17.6|Parametrized surfaces|cylindrical,spherical,vector-functions|$\mathbf n=\mathbf t_u\times\mathbf t_v$|Two parameters sweep a surface. The tangent vectors give the normal.|A parameter range that covers the surface twice.
surface-area|31|17.6|Surface area|surface-param,double-general|$dS=\sqrt{1+z_x^2+z_y^2}\,dA$|The stretching factor converts shadow area to surface area.|Forgetting the factor $r$ after switching to polar.
surface-scalar|32|17.6|Surface integrals of scalar functions|surface-area|$\iint_Sf\,dS=\iint_Rf\,\lVert\mathbf t_u\times\mathbf t_v\rVert\,dA$|Evaluate the function on the surface and weight by area.|Leaving $z$ in the integrand.
surface-flux|33|17.6|Flux through oriented surfaces|surface-scalar,divergence|$\iint_S\mathbf F\cdot\mathbf n\,dS=\iint_R(-fz_x-gz_y+h)\,dA$|Flux measures flow through a surface in the chosen direction.|Using the upward normal when the downward one is required.
stokes|34|17.7|Stokes' theorem|curl,surface-flux,greens-circulation|$\oint_C\mathbf F\cdot d\mathbf r=\iint_S(\nabla\times\mathbf F)\cdot\mathbf n\,dS$|Circulation around a boundary equals the flux of curl through any surface with that boundary.|Boundary direction that disagrees with the normal.
stokes-surface-choice|35|17.7|Choosing the surface in Stokes' theorem|stokes|$\iint_{S_1}=\iint_{S_2}$ for equal boundaries|Swap a hard surface for a flat disk with the same oriented boundary.|Swapping surfaces for a field that is not a curl.
divergence-theorem|36|17.8|The divergence theorem|divergence,surface-flux,triple-integrals|$\iint_S\mathbf F\cdot\mathbf n\,dS=\iiint_D\nabla\cdot\mathbf F\,dV$|Outward flux through a closed surface equals total divergence inside.|Applying it to a surface that is not closed.
divergence-open|37|17.8|Closing surfaces, holes and singularities|divergence-theorem|$\iint_{\text{open}}=\iiint_D\nabla\cdot\mathbf F\,dV-\iint_{\text{cap}}$|Add a cap, use the theorem, subtract the cap. Cut out singular points.|Ignoring a singularity inside the region.
theorem-selection|37|17.3-17.8|Choosing the right theorem|ftli,greens-circulation,stokes,divergence-theorem||Ask whether the object is a curve or a surface, whether it is closed, and what the field allows.|Picking a theorem by its look instead of its conditions.
"""
TITLES = {0: "Prerequisites"}


def build():
    ch = json.loads(pathlib.Path("content/lessons.json").read_text())
    out = []
    for r in ROWS.strip().splitlines():
        i, l, sec, name, pre, rel, exp, trap = r.split("|") if r.count("|") == 7 else fix(r)
        l = int(l)
        out.append(dict(id=i, lesson=l, section=sec, name=name, area=next(a for a, x, y in AREAS if x <= l <= y), prereqs=[p for p in pre.split(",") if p],
                        relation=rel, explain=exp, trap=trap, official=l > 0))
    ids = {s["id"] for s in out}
    assert len(ids) == len(out) and all(p in ids for s in out for p in s["prereqs"])
    assert {s["lesson"] for s in out} >= set(range(1, 38))
    pathlib.Path("content/skills.json").write_text(json.dumps(dict(areas=[a[0] for a in AREAS], lessons=ch, skills=out), indent=1, ensure_ascii=False))
    print(len(out), "skills,", len(ch), "lessons")


def fix(r):  # the relation itself may contain |
    a = r.split("|"); return [*a[:5], "|".join(a[5:-2]), a[-2], a[-1]]


if __name__ == "__main__":
    build()
