# Task 2 — Shape Modelling with Circles

Desktop application for the Geometric Modelling course. The user places
circles on the screen with the mouse and the program builds a tube-like
shape around them, in the order the circles were placed.

https://github.com/user-attachments/assets/b7808328-bb88-4180-8ddd-5323b3ee56af

Both methods offered by the task sheet are implemented:

| Method | Source | Idea |
| --- | --- | --- |
| **Skinning (Hermite)** | Kunkli & Hoffmann, *Skinning of circles and spheres*, CAGD 27 (2010) 611–621 | Find where the shape should touch each circle, read off the tangent there, and join consecutive points by local Hermite arcs. The result **interpolates**: it touches every circle. |
| **Disk Bézier** | Lin & Rokne, *Disk Bézier curves*, CAGD 15 (1998) 721–737 | Treat the circles as control disks. The centre curve is an ordinary Bézier curve over the centres, the radius is a Bézier function over the radii, and the shape is the envelope of the moving disk. The result **approximates**: only the first and last disk are touched. |

Both can be shown at the same time, which makes the difference between
interpolation and approximation immediately visible.

## Running

```bash
uv pip install -r requirements.txt
uv run main.py
```

Python 3.9 or newer. The only runtime dependencies are `numpy` and
`PySide6`.

## Controls

| Input | Action |
| --- | --- |
| left click, then left click | place a circle: first the centre, then the radius |
| left drag inside a circle | move it |
| left drag on a circle's outline | resize it |
| right click | delete the circle under the cursor |
| middle drag | pan |
| mouse wheel | zoom around the cursor |
| `SPACE` | cycle Skinning → Disk Bézier → Both |
| `F` / `C` / `T` | toggle fill / contact points / tangent vectors |
| `Z` | undo the last circle |
| `R` | fit the view |
| `DELETE` | clear everything |
| `ESC` | cancel the circle being placed |

The side panel carries the same options, the five example
configurations, the shape parameter and the sampling density, plus
save/load of a circle set as JSON.

## Project layout

```
Code/
├── main.py                 entry point
├── viewer.py               Qt window: canvas, interaction, control panel
├── circle_utils.py         shared geometry (see below)
├── presets.py              example configurations
├── algorithms/
│   ├── __init__.py         the ALGORITHMS registry
│   ├── skinning.py         Kunkli & Hoffmann
│   └── disk_bezier.py      Lin & Rokne
└── tests/                  pytest suite
```

The layout mirrors Task 1: `algorithms/__init__.py` exposes an
`ALGORITHMS` dictionary, and every method returns the same
`ShapeResult` container, so the viewer draws any method without knowing
anything about it. Adding a third method means adding one file and one
dictionary entry.

## Method 1 — Skinning by local Hermite arcs

### Admissible configurations

Definition 1 of the paper restricts the input. `check_admissibility`
tests all three conditions and reports violations in the window
instead of refusing to draw, so the effect of a bad configuration stays
visible:

1. no circle may vanish inside the union of the others,
2. two disks may only intersect when their indices differ by at most
   two (this is what rules out closed loops),
3. the radical centre of three consecutive circles must lie outside all
   three of them.

### Localising the contact points

For an inner circle $c_i$ the two contact points are given by the two
**circles of Apollonius** of $c_{i-1}$, $c_i$, $c_{i+1}$ — the circles
touching all three with matching orientation.

The solver in `circle_utils.apollonius_circles` linearises the problem.
Two oriented circles $(c, \rho)$ and $(c_i, r_i)$ touch with matching
orientation exactly when $\mid c − c_i \mid \ = \ \mid \rho − r_i \mid$. Squaring and
introducing $S = \mid c \mid^2 − \ \rho^2$ gives

$$2 x_i x + 2 y_i y − 2 r_i \rho − S = x_i^2 + y_i^2 − r_i^2$$

which is linear in $(x, y, \rho, S)$. Subtracting the equations of two
pairs of circles removes $S$ and leaves two linear equations, so the
centre becomes an affine function of the signed radius. Substituting
back into one quadratic equation yields a quadratic in $\rho$ whose two
roots are the two solutions. The contact point then follows from the
single formula

$$p = c_i + r_i (c − c_i) / (r_i − \rho)$$

which covers internal and external contact at once.

For the **first and last circle** there is no triple, so the contact
points come from the two common external tangent lines of the first two
and the last two circles, as the paper prescribes.

When the three centres are **collinear** the radical lines are parallel,
the linear system is singular and no Apollonius circle exists. This is
the special case the paper handles with common tangent lines, and
`apollonius_contact_points` falls back to exactly that. The *Equal
chain* preset exercises it: the result is the pair of straight offset
lines with semicircular caps, which is the correct answer.

### Separating the two groups

Each circle now carries two points and one has to go to the left skin
$s(t)$, the other to the right skin $\bar{s}(t)$. The paper derives the split
from the position of the radical centre, with a case distinction on the
turning direction. This implementation reads it straight off the second
requirement of Definition 2 instead: the tangent of the left skin can be
rotated clockwise by 90° onto the direction of the centre, which puts
the outward normal of a left contact point on the left-hand side of the
direction of travel. The two rules agree, and this one needs no case
distinction. It also fixes the tangent *directions* at the same time:

`left:` $v = R(-90^\circ) \ n$ $\qquad$ `right:` $\bar{v} = R(+90^\circ) \ \bar{n}$

where $n$ is the outward unit normal at the contact point.

### Tangent lengths

Only the lengths are left. Slabaugh's method derives them from the
radius alone, which misbehaves when the radii and the distances are not
comparable. Following the paper, the length here is the distance of the
contact point from the **radical line** of the two circles the arc
connects, multiplied by a global shape parameter — the radical line
carries information about both the radii and the distance. The paper
reports 2 as the most natural value; the slider in the panel varies it
from 0.2 to 5 so the effect can be seen.

Because the length depends on the *pair* of circles, a point generally
gets two different tangent lengths for its two neighbouring arcs. The
direction is shared, so the skin is $G^1$ but not $C^1$ — exactly what the
paper claims.

### The arcs

Each pair of consecutive points of one group is joined by the cubic
Hermite arc

$q(t) = H_0^3(t) q(0) + H_1^3(t) q(1) + H_2^3(t) q^′(0) + H_3^3(t) q^′(1)$  

$H_0^3(t) = 2 t^3 - 3 t^2 + 1 \qquad H_1^3(t) = -2 t^3 + 3 t^2$
$H_2^3(t) = t^3 - 2 t^2 + t \qquad \ \ H_3^3(t) = t^3 - t^2$

The two skins are closed into one tube by capping the first and last
circle with the arc running around their outer side.

## Method 2 — Disk Bézier curves

A disk Bézier curve over control disks $⟨P_k⟩ = (c_k ; r_k)$ is

$$\langle Q \rangle (t) = \sum_k \langle P_k \rangle B_k^n(t)$$

Under the disk arithmetic of the paper this separates into a centre
curve and a radius function, both ordinary Bézier:

$c(t) = \sum_k c_k \ B_k^n(t) \qquad \ \ r(t) = \sum_k r_k B_k^n(t)$

Both are evaluated with de Casteljau's algorithm, which stays stable for
the higher degrees you get from placing many circles.

The visible boundary is the **envelope** of the moving disk, i.e. the
simultaneous solution of

$\mid p - c(t) \mid^2 = r(t)^2 \qquad\qquad\qquad \, \, $ ($p$ is on the circle)
$c^{'}(t) \cdot (p - c(t)) = -r(t) r'(t) \qquad$ (the circle is tangent there)

Writing $p − c$ in the frame of the unit tangent gives the closed form

$p(t) = c + \frac{r}{\|c'\|^2} \left( -r' c' \pm \sqrt{\|c'\|^2 - r'^2} \, c'^\perp \right)$

Real solutions need $\|c'\| \gt \mid r' \mid$: where the radius grows faster than
the centre moves, the family of disks has no envelope. The program
detects this, reports it in the window, and draws only the part of the
curve that exists. With equal radii the formula collapses to the two
offset curves of the centre curve at the common radius, which is the
special case noted in the paper and is covered by a test.

## Example configurations

| Preset | What it shows |
| --- | --- |
| Snake | an ordinary waving chain with shrinking radii |
| Bulb | a narrow neck opening into a wide head — large radius changes |
| Arch | the simplest non-trivial case, three circles |
| Equal chain | collinear centres and equal radii: the degenerate case |
| Spiral | a strongly turning chain, deliberately kept under a full turn so that it stays admissible |

## Tests

```bash
python -m pytest
```

75 tests. They check the mathematics rather than the pixels:

- **Geometry** — radical lines really equalise tangent lengths, radical
  centres really have equal power to all three circles, common external
  tangents are orthogonal to both radii, Apollonius solutions really
  touch all three circles, de Casteljau agrees with the Bernstein form,
  Bézier derivatives agree with a numerical derivative, and a Hermite
  arc reproduces its own boundary conditions.
- **Skinning** — contact points lie on their circles and outside all
  other circles, the left/right split obeys Definition 2 literally
  (rotating the tangent by ∓90° has to point at the centre), the skin
  reaches every circle without cutting into it, the sampled curve is
  tangent there, the collinear equal-radius case produces exactly
  straight offsets, and the input circles are never modified.
- **Disk Bézier** — envelope points satisfy both defining equations to
  1e-7, the curve starts and ends at the outer control disks, the radius
  respects the convex hull property, constant radii give true offset
  curves, and a configuration with no envelope is reported rather than
  drawn wrongly.
- **Presets** — every example is admissible and builds a finite closed
  shape with both methods.

## References

- R. Kunkli, M. Hoffmann: *Skinning of circles and spheres*, Computer
  Aided Geometric Design 27 (2010) 611–621.
- Q. Lin, J. G. Rokne: *Disk Bézier curves*, Computer Aided Geometric
  Design 15 (1998) 721–737.
