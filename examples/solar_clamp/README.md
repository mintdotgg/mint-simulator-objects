# solar_clamp: a solar module, its tracker rail and the clamps that hold it

One framed utility-scale module (2384 x 1303 x 35 mm, 37.9 kg) with its real frame section, and the piece of single-axis tracker under it: round tube, two rails, two mid clamps shared with the neighbour module, two end clamps, each closed by a turning M8 bolt.
The module is let down beside its place, slid home under the clamps and bolted; `check_mount()` then says whether it is mounted right and, if not, what is wrong and at which clamp.

![The clamp cut through its bolt, the whole piece, and the yaw curve](solar_clamp.png)

## Run it

```
pip install mujoco numpy matplotlib        # made with MuJoCo 4.2.0
python solar_clamp.py                      # writes solar_clamp.xml and solar_clamp.usda
python test_solar_clamp.py                 # all checks and the tolerance table on 3 processes, about 2.5 minutes; writes tests.json
python test_solar_clamp.py core files      # the short version, 10 seconds
python picture.py                          # solar_clamp.png
```

`solar_clamp.xml` opens by itself and has three keys: `above` (over the tracker, clamps open), `placed`, `tight`. Every size is a number in `S` at the top of `solar_clamp.py`; `mjcf(W=1134, L=2278, MASS=32)` makes another module.

```python
import solar_clamp as sc
r = sc.check_mount(model, data)     # r["ok"], r["faults"] = [("not_home", 2, "the clamp holds 7.4 mm of the frame, 10 needed")], r["clamps"], r["holes_off"]
```

## How far may the module be off when it is let down?

100 random tries for each value; the other errors small and random, friction 0.21 to 0.45. "By the rule" means at least 10 mm of frame under both mid clamps and 15 mm on the rail, as the module maker asks.

| Error of the hand | All 100 tries reach the clamps by the rule | What happens beyond |
|---|---|---|
| along the tube (x) | -8 to +24 mm | from -10: the frame lies on the clamps; from +26: it slips off the rail |
| across the tube (y) | up to 200 mm | 240 mm: it tips over the end of the rail. Nothing corrects y: the module stays where it was let down |
| height | -10 to +8 mm | +9 mm: 78 of 100, +10 mm: 57, the frame runs against the edge of the open clamp |
| **yaw** | **0.2 degrees** | 0.3: 99 of 100, **0.4: 54, 0.5: 23**, 1.0: 5 |

Yaw is the tight one. Up to 1.5 degrees the clamps still close on the frame in all 100 tries, but with less than 10 mm, which is hard to see from above. `check_mount` names it.
The reason is a jam: a push on the middle of the module turns it straight against the two clamps only while the friction there stays below 200 / 651 = 0.31 (half the clamp spacing over half the module width).

The hand in this test is an assumption: a six-axis spring as for suction cups on an arm (20 N/mm sideways, 600 Nm/rad in yaw), it carries the weight and pushes home with 120 to 180 N. Change `Rig.hand` to your own and run the table again.

## Tested values

| Test, simulated in MuJoCo at a time step of 1 ms | Value | Need |
|---|---|---|
| Bolt tightened with 18 Nm: clamp force | 8,966 N | 9,000 +-5 % |
| Driver off for 5 s: the bolt has turned back | 0.0 degrees | < 0.5 |
| Uplift 1,500 Pa (4,660 N): the module moves | 0.0003 mm | < 0.5 |
| Uplift 2,400 Pa (7,455 N), wind class of the data sheet | 0.0005 mm | < 0.5 |
| Uplift 4,800 Pa (14,910 N), twice that | 0.001 mm | < 0.5 |
| The frame leaves the rail at | 6,300 Pa | |
| Clamps open, 1,500 Pa for 0.1 s: the module moves | 772 mm | > 50 |
| Same clamp force, thread without friction, 2,400 Pa for 3 s | 12.7 mm | > 1, a control |
| At rest for 2 s, loose and clamped: largest movement of a corner | below 0.001 mm | < 0.2 |
| Ten drops from 50 mm, up to 2 degrees askew: deepest overlap of two parts | 1.29 mm | < 1.8, the flange of the frame, the thinnest part that touches |
| Eight ways to mount it, right and wrong, 25 random variants of each: named rightly | 200 of 200 | 200 |

**In the air.** Held at two points of one long side the module hangs and swings: 1.90 s for one swing, as calculated by hand from mass and inertia. Stopped from 0.5 m/s in 0.1 s it swings 4 to 20 degrees to each side, depending on how long the hand ran before the stop; at 17.5 degrees the lower edge sweeps 0.79 m. Each point holds 186 N at rest and at most 196 N. Held level by four cups on the glass, each cup pulls 93 N and takes 47 N sideways in the same stop.

**What `check_mount` tells apart:** `frame_on_clamp`, `clamp_on_glass` (a hooked clamp too deep for this frame), `turned` (by 180 degrees; the three junction boxes sit in the middle of this module, so only the side of the plus lead gives it away), `not_home` (less than 10 mm under the clamp), `clamp_missed`, `clamp_open`, `off_rail`, `not_down`, `little_rail`, `upside_down`, `clamp_not_fitted`. `holes_off` gives the distance of the 400 mm mounting holes from the slots in the rail, for trackers that bolt from below.

**Time step.**

| Step | Clamp force at 18 Nm | Parts sink into each other | Speed, one core of a busy machine |
|---|---|---|---|
| 0.2 ms | 9,086 N | 0.04 mm | 3 times faster than real time |
| 0.5 ms | 8,845 N | 0.04 mm | 6 times faster than real time |
| 1 ms | 8,965 N | 0.08 mm | 9 times faster than real time |
| 2 ms | 8,906 N | 1.63 mm | 28 times faster than real time |
| 4 ms | 5,617 N | 4.06 mm | 49 times faster than real time |

Rest is quiet at every step. The bolt needs 1 ms: at 2 ms it works, but its head sinks more than a millimetre into the clamp. Contacts are set to twice the time step by `mjcf(dt=...)`.

**Isaac Sim.** `solar_clamp.usda` was run in PhysX (ovphysx, on the CPU), not in Isaac Sim itself: `test_physx.py`, 8 of 8 checks pass at 500 steps a second, with the same hand and the same loads; at 120 steps the clamped module moves 0.05 mm at 4,800 Pa. Two differences: the bolt is a drive that pulls with at most 9,000 N (`clamp_1` to `clamp_4`, target -10 mm closed, +8 mm open), and a clamp weighs 20 kg, because PhysX passes only about 1,000 N through a light part between a drive and a 38 kg module.

## Sources

| Size | Value | Source, page of the PDF |
|---|---|---|
| Module, mass, glass, frame section 30 x 35, holes at 400, 790 and 1400 mm, hole rows 1262 mm apart | 2384 x 1303 x 35 mm, 37.9 kg, 2.0 + 2.0 mm | [Module data sheet CS7N-TB-AG V1.91, May 2026](https://www.canadiansolar.com/wp-content/uploads/sites/3/2026/05/CS-Datasheet-TOPBiHiKu7_CS7N-TB-AG_v1.91_F43M_L4A_TX.pdf), p. 2 |
| Load class | 5,400 Pa snow, 2,400 Pa wind | the same, p. 1 |
| Walls of the frame, lip 11 mm wide, glass 3.3 mm under its top | read off the vector drawing, +-0.2 mm | the same, p. 2 |
| Clamp overlap at least 10 mm, frame on the rail at least 15 mm | table 4 | [Installation manual US 3.3, July 2026](https://www.canadiansolar.com/wp-content/uploads/sites/3/2026/07/CS_Installation-Manual_PV-Modules_US-v3.3-EN.pdf), p. 19 |
| Clamps on a tracker: at least 400 mm apart, 40 mm long, rail 50 +-10 mm high, **+-1,500 Pa** | | the same, p. 29 |
| Clamp reaches 11.5 mm; frame 65 +-5 mm over the tube; M8, 16 to 20 Nm | | the same, p. 22, p. 28, p. 16 |
| Round tube 125 mm | | [Tracker webinar, 2020](https://www.osti.gov/servlets/purl/1820397), slide 14 |
| Rail 105 mm wide, 2.0 mm steel, 62 mm high; gap between modules 14.5 mm; torque = 0.25 x diameter x force; friction 0.3 | | [Structural calculation of a tracker, Connecticut, petition 1652, 2025](https://portal.ct.gov/-/media/csc/3_petitions-medialibrary/petitions_medialibrary/mediapetitionnos1601-1700/pe1652/petitionersubmissions/summary-of-duratrack-hz-solar-tracker.pdf), p. 90, p. 3, p. 68, p. 99 |

The mass adds up: frame 3.1 kg from the drawn section, glass 30.9 kg from its thickness, which leaves 3.5 kg for film and cells and 0.45 kg for boxes and leads.

## Estimated

- **Clamps and rail as a set.** Sizes come from three makers and are not one product. Leg, foot and opening of the clamp, length of the rail (460 mm; the public one has 432), its flat ends and its dip, the strap, the wall of the tube (3 mm).
- Centre of mass and inertia: calculated from the parts, not on the data sheet. Depth of the junction boxes (14 mm) and the side of the plus lead.
- Friction of steel on aluminium: 0.3, the value the calculation uses for galvanized steel.
- The hand, its stiffness and its errors.

## Not tested, not modelled

- **Strength.** All parts are rigid: nothing bends, yields or breaks, neither glass nor clamp. The holding tests show that geometry, thread and clamp force hold. The real limits are lower: the module maker allows +-1,500 Pa for clamps on a tracker, and a public 400 mm mount is rated for 5,558 N of uplift per module, about 1,800 Pa.
- Sag of the module. The manual allows up to 25 mm at the corners on a tracker.
- The clamps go up and down on a guide and cannot tilt. An end clamp waits 90 mm beside the module until it is "fitted" and is then pushed in; in reality somebody brings it.
- The mounting holes are drawn and marked by sites, but not cut out of the touching shape. Bolting from below is not simulated.
- Nothing was compared with a real module, clamp or robot.

CC0 1.0: use it for anything.
