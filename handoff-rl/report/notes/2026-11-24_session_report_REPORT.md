# SafeLIBERO flashcards — where things stand, 20–24 November 2026

Written for someone picking this up cold. Plain language, no shorthand.

## What the project is trying to do

We want to teach a robot policy to steer around an obstacle it would otherwise hit. The method is
"counterfactual flashcards": take a recorded rollout where a robot arm carries an object to a
basket, put an obstacle in its path, and rewrite the next eight actions so the arm bends sideways
around the obstacle and comes back to the same endpoint. Each intruding card is paired with a
"harmless twin" — the same frame with the obstacle moved clear and the actions left alone — so the
policy learns to bend only when something is actually in the way.

The benchmark is SafeLIBERO (THURCSCT), four tasks: pick up the bbq sauce / chocolate pudding /
milk / orange juice and place it in the basket. 200 recorded rollouts, 136 of which collide.

## The three ways a card can be made

1. **Moved cards** — search along the recorded path for a position where the obstacle can be put
   so that it intrudes on the arm's swept volume, then relabel. Found automatically.
2. **In-place cards** — the scene's own obstacle already stands in the path, so nothing is moved.
   Found automatically. Added 20 November.
3. **Hand placement** — a local web app (the "placer") where a person drops the obstacle on a
   top-down view of the frame. Built to get past the yield limit of rule C. This is what the
   session on 23–24 November was using.

## The rules a card must satisfy

- **Rule A** — the obstacle must be at least 2 cm from every object that is not the table,
  including the object being carried. Added 13 November after a frame review found cards where the
  obstacle was balanced on top of the target book or caught mid-fall. The *requirement* is "must
  not overlap, touch or rest on anything"; the 2 cm is a margin that was chosen, not derived.
- **Rule B** — after settling, the obstacle is at rest and touches nothing but the table.
- **Rule C** — the obstacle must sit far enough ahead that the bend has room to finish. The placer
  deliberately drops this rule, because a person chose the spot.
- **Intrusion** — the obstacle must actually overlap the arm's swept volume, by 2 to 8 cm.
- **Calibrated replay** — the relabelled chunk is replayed: it must not touch the obstacle and
  must land within 2 cm (plus that controller's own tracking error) of where the original chunk
  ended.

## What happened on 20 November

Varun measured the obstacle outline on the placer page and found it about twice too large. That
started a chain of measurement defects, each found by looking at a picture rather than at a table.

1. **Widths were 1.3 to 1.85 times too large.** The width function used MuJoCo's bounding-sphere
   radius for box shapes. That radius is the half-diagonal, so a 1.3 cm-thick panel was modelled as
   a 13.4 cm cube. The four panels under each obstacle hulled to a 26 cm footprint against a true
   14 cm. This had inflated rule C's requirement, the length of the bend, and the drawn outline.
2. **`mj_geomDistance` is not a distance function.** It inflates both shapes by the search cap
   before testing them, so for box pairs it returns a penetration of the *inflated* boxes: two
   geoms 26 cm apart read −32.49 cm. Its positive readings change with the cap (+1.17 cm at one
   setting, +0.18 cm at another, true answer 2.20 cm), and real overlaps saturate (box-box returns
   half the true overlap). Replaced with the exact GJK distance the safety monitor already used.
3. **Intrusion was redefined** (approved before any number was reported) as the overlap of the
   obstacle hull and the swept arm hull, projected onto the card's bend direction — exact, and
   equal to the sideways distance the arm must travel to clear the obstacle. A test enforces that
   anything the exact distance says is separated cannot report an intrusion.
4. **Card names collided** — the name omitted the offset, so 11 of the old 102 cards shared names
   and were scored twice or not at all.
5. **The harmless twin rule changed**: clearance measured at the closest pose rather than against
   the whole swept volume, and the obstacle must still cover 200 pixels of the camera frame.

Yield after that work (each number against the one it replaced):

| | new | old |
|---|---|---|
| valid placements (funnel, 200 rollouts) | 87 | 102 |
| valid moved cards | 58 | 52 |
| valid in-place cards | 96 | 95 built, untrusted |

Distinct source rollouts behind each: 11, 11, and 30. The moved set is 54/58 milk — effectively one
task. The in-place set spreads across all four, which is why it is the more promising route.

## What happened on 23–24 November

Varun used the placer by hand and found four more defects by eye. All are fixed and committed.

1. **Rule A was still broken.** The exact-distance fix on the 20th was applied to one function, but
   the function that *is* rule A had its own private copy of the old call. A placement whose true
   nearest approach to the basket was +2.77 cm was rejected as "touches the basket at −20.6 cm".
   This gate also runs in the automatic sweeps, so the three yield numbers above are **too low by
   an unknown amount**.
2. **The top-down view was showing internal debug geometry** — a marker line along the gripper axis
   and the robot's green collision hulls — and the mask built from that render mislabelled the
   marker's pixels as part of a robot geom.
3. **The occupancy mask labelled pixels by matching against the collision-geom list**, and an
   object's *visual* geoms are not in that list. 71% of the obstacle's own pixels were therefore
   labelled "some other object", so the page turned the footprint red whenever the obstacle was
   moved near where it already stood — overlapping itself.
4. **The camera was the wrong one.** MuJoCo's scene carries a stereo pair; the image is rendered
   from the midpoint but the code read the left eye, 3.4 cm away, and took the focal length from
   the requested field of view rather than the frustum actually used. Every click was converted to
   a world point about 3.6 cm from where it was aimed, and the obstacle outline was drawn 16 pixels
   off the obstacle. This is why placements that looked 5 cm clear came back touching.

Also fixed: the server froze twice because it spoke HTTP/1.1 while single-threaded, so it sat
blocked on the browser's idle connection; rule A was being judged *after* a 20-step settle, so
physics could shove a bad placement clear and the rejection then said only "the obstacle is
moving"; the settle integrated the robot against a stale actuator target, which whipped the arm
through the scene at 14.6 rad/s and knocked the obstacle over.

## The finding that matters most

With everything measured correctly, a scan of all 1,124 queued moments asked: does *any* legal
placement exist here? It tried 220 positions per moment.

| task | moments with at least one legal placement | scanned |
|---|---|---|
| bbq_sauce | 15 | 162 |
| chocolate_pudding | 69 | 660 |
| milk | 49 | 160 |
| orange_juice | 7 | 142 |
| **total** | **140 (12%)** | **1124** |

**88% of the frames offered for hand placement admit no legal placement at all.** Where a frame is
placeable it is comfortable — a median of 12 valid spots. The scenes are simply crowded: eight
groceries on a one-metre table, and a 2 cm clearance demanded from every one of them.

## The open question

Is 2 cm the right margin? Its stated purpose is that the obstacle must not overlap, touch or rest
on anything — and rule B already enforces exactly that after settling. The 2 cm was partly
compensating for a distance function that has since been replaced with an exact one. A scan is
running now that records the limiting distance for every candidate, so the yield at 2, 1.5, 1 and
0.5 cm can be compared before changing anything.

Three options on the table:
1. keep 2 cm and hand-place only the 140 placeable moments;
2. reduce the margin to 1 cm, keeping "must not touch, must be at rest" as the hard rule;
3. drop hand placement for the crowded tasks and rely on in-place cards, which need no margin
   because the obstacle is already where the scene put it.

## What to be sceptical about

Every defect above was found by looking at a picture, never by reading a table — wrong numbers look
exactly like right ones. Three things follow:
- the three yield numbers predate the rule A fix and are lower bounds, not counts;
- `step0_gate.py` still contains two copies of the discredited distance call, used by an earlier
  chapter's reference gate;
- there is no test suite over the measuring tools. One is specified but not yet written: distances
  between shapes at known separations, widths against the camera image, one known-good and one
  known-bad placement, and no two cards sharing a name.

## Where the work lives

Repository `vla-safety-interp`, directory `src/displacement`. Code: `flashcards/flashlib.py` (the
rules and the measurements), `safelibero/` (the sweeps and card builders), `placer/` (the web app).
Data under `/data_new/vchandr2/data/safelibero/`. Nothing is ever deleted: superseded cards and
placements are marked, and every superseded file is kept beside its replacement.

Commits, newest first: 8b91773, 297c60a, f6042cc, c55f183, 64745c3, c1140d3, 4cd8165, 1dca8e0,
69fb166, 5b653f8, 81bf17c, 2f053f9, 5392fd1, 00c1c17, 2d2efff, f30d74c, 006eaf1.
