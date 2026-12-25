# A studded brick that is hollow, and clutches

![Left: two plain studded bricks and two gripper pads. Right: the pull a grasp withstands, for a box and for the true shape](stud_brick.png)

A plain 2x4 studded toy brick whose **collision shape** has the eight studs, the hollow underside, the three support tubes, the two webs and the twelve ribs, in 51 convex pieces; a second one clutches onto it through 0.09 mm of interference and friction, with the pull-off force (`clutch_N`) and the press-on force (`ramp`) as parameters (no weld, no magnet).
A small grasp experiment shows what that shape changes for a two-finger gripper, in MuJoCo and in OvPhysX.

CC0. No maker's product, no name on it. No real brick and no real gripper was measured.

| File | What it is |
|---|---|
| `stud_brick.xml`, `stud_brick.usda` | two bricks of 16 mm pitch, one clutched on the other. Same collision pieces in both |
| `stud_brick_8mm.xml` | the small size, 8 mm pitch. MJCF only, see "Not solved" |
| `stud_brick.py` | makes them; every size and force stands at the top |
| `test_stud_brick.py` | 33 checks in MuJoCo, about a minute on three cores |
| `test_ovphysx.py` | 11 checks in OvPhysX on the CPU, about 45 seconds |
| `grasp.py` | the grasp experiment alone, with the full table |

```
pip install mujoco numpy scipy matplotlib
python stud_brick.py && python test_stud_brick.py && python grasp.py
python -m venv ovx && ovx/bin/pip install ovphysx physx-usd-schemas newton-usd-schemas numpy scipy mujoco && ovx/bin/python test_ovphysx.py all 10
```

## What the experiment says

Two flat pads, 25 mm wide, 20 N a finger, pad friction 0.45, random offsets (8 mm along the brick, 2 mm across, 5 degrees). "Pull" is the force straight down at which the brick has slid 5 mm. Medians:

| Collision shape | Pads | Pull, held by the sides | Pull, pinched at the studs | Twist about the vertical, sides / studs |
|---|---|---|---|---|
| one box (studs' height included) | stiff | 18.5 N (OvPhysX 18.6) | 18.5 N (18.6) | 888 / 887 N mm |
| one box | give 12.9 mm | 18.4 (18.6) | **18.3** (18.6) | 887 / 887 |
| true, 51 pieces | stiff | 18.2 (18.6) | 18.2 (15.2) | 887 / 563 |
| true, 51 pieces | give 12.9 mm | 18.4 (18.6) | **5.0** (4.9) | 887 / 557 |
| true, 51 pieces | give 12.5 mm | 18.4 | **18.2** (15.5) | 887 / 566 |
| one convex hull | either | 18.4 | 0, not held | 887 / 0 |

MuJoCo: 20 offsets, repeated with 20 others. OvPhysX: 10. Friction 0.30 and 0.60 give the same picture (`python grasp.py`): 12.3 against 3.3 N and 24.4 against 6.6 N for the true shape on pads that give 12.9 mm.

1. **A box cannot tell a stud pinch from a side grasp**, whatever the pads.
2. **True studs alone do not make the pinch weak.** With stiff pads it pulls as hard as a side grasp in MuJoCo and 18 % less in OvPhysX; but it stands 37 % less twist.
3. **Studs and yielding pads together do, and it is a switch, not a slope.** Over the studs the brick is 25.4 mm wide instead of 31.8. If the pads give more than half of that, 12.7 mm, the jaws are fully shut before the pads reach their stop, and only the pad spring presses (5.1 N instead of 20). At 12.5 mm of travel the pinch is back at 18 N.
4. **Turned by 90 degrees the pinch is back too:** lengthwise the brick is 57.4 mm wide over the studs, the pads reach their stop, and the stud pinch holds 12 N (7.5 to 18).
5. A convex hull errs the other way: its bevel pushes the pads off the studs for every friction tried.
6. In a heap or a stack the coarse shapes are 4.6 mm too high: the second brick rests at 23.8 mm instead of 19.2.

## Tested values

| Test | MuJoCo 4.2, 0.5 ms | OvPhysX 0.8.1, 240 Hz, 64 position iterations |
|---|---|---|
| Two bricks at rest: height off by | 0.00 mm | 0.0 mm |
| Pull-off, 10 N asked | 10.3 N | 11.4 N |
| Pull-off when 6, 12 or 18 N is asked | within 5 % | not tried |
| Press-on | 10.8 N at 10 mm/s | 12.0 N |
| Press-on when the ramp is 1.2, 0.3 or 0.15 mm long | 10.8, 12.0, 14.4 N; pull-off stays 10.3 | not tried |
| Holds 0.9 of the force, lets go at 1.15 | yes, yes | not tried |
| Creep under half the force | 0.03 mm in a second | 0.16 mm in a second |
| Soft wrist, up to 0.4 mm and 1 degree off, five seeds | seats every time, 10.9 N at most | not tried |
| Offset by two studs, four of eight hold | 0.51 of the force | not tried |
| 8 N sideways at half height; 20 N at the lower edge | stays on, 0.03 and 0.10 mm | 8 N: 0.21 mm |
| Pushed across at half height, it tips off at | 19 N | not tried |
| Tower of four | moves 0.0 mm in 3 s; hangs together when lifted by the top one | 0.004 mm in 2 s |
| Dropped at 1 m/s on the table and on a brick | sinks in 0.56 mm at most, nothing goes through | nothing goes through (six turns) |
| Fingertip at 0.5 m/s, then 30 N | sinks in 0.64 mm at most (roof 1.6) | not tried |
| 8 mm size: pull-off, 10.6 N asked | 10.8 N | see "Not solved" |

## Step time and solver: what the thin walls need, what it costs

**MuJoCo.** 0.5 ms when things meet at 1 m/s. The clutch itself does not care (10.3 N from 0.25 to 2 ms), the walls do:

| Step | 0.25 ms | 0.5 ms | 1 ms | 2 ms |
|---|---|---|---|---|
| A brick dropped at 1 m/s sinks in (walls 1.5 mm) | 0.40 mm | 0.56 | 1.6 | 2.6 |

Settings in the file: implicitfast, elliptic cone, `impratio 100`, `multiccd` on, contacts `solref 0.001 1`, `solimp 0.99 0.999 0.0001`. With `impratio 10` a clutched brick creeps ten times faster; at 1000 grasps let go early (a solver artefact). With `multiccd` off the clutch has half its force.

**OvPhysX.** The clutch is a compliant contact (stiffness on the material `clutch`), and it needs position iterations:

| 10 N asked | 120 Hz, 16 it. | 120 Hz, 64 | 240 Hz, 16 | 240 Hz, 64 | 500 Hz, 32 |
|---|---|---|---|---|---|
| Pull-off | 4.3 N | 10.5 | 6.5 | 11.4 | 11.3 |

It also depends on how long one pulls: at 240 Hz and 64 iterations 11.8 N over half a second, 11.4 over one and 9.9 over three.

The convex pieces in the USD stand in millimetres under a scale of 0.001. Given in metres, PhysX cuts up to 0.15 mm off ribs and tubes this small, more than the 0.09 mm that make the clutch.

**Speed**, steps a second on one core of a shared machine, so take it as a rough size:

| | 1 brick on a table | 50 bricks in a heap |
|---|---|---|
| MuJoCo, one box | 150,000 to 220,000 | 4,600 to 4,900 |
| MuJoCo, one hull | 200,000 to 240,000 | 900 to 1,300 |
| MuJoCo, true shape, 51 pieces | 80,000 to 130,000 | 250 to 270 |
| MuJoCo, tubes as solid cylinders, 30 pieces (`tubes="solid"`) | 85,000 to 140,000 | 260 to 300 |
| OvPhysX on the CPU, true shape | 3,000 | 140 to 220 |

The true shape costs about half the speed for one brick and 17 to 20 times for a heap of 50, mostly through its contacts (870 instead of 300), not its pieces. 0.5 ms steps; the box heap had rested longer. Nothing was timed on a GPU.

## Sources of the sizes

- **[A]** Google DeepMind, dm_control, brick of this size for MuJoCo, Apache-2.0: [model](https://github.com/google-deepmind/dm_control/blob/main/dm_control/entities/props/duplo/duplo2x4.xml) (pitch 16, 63.6 x 31.8 x 19.2, stud 9.4 x 4.6, tube 13.4, tube end 2.0 above the edge, walls 1.6), [tests](https://github.com/google-deepmind/dm_control/blob/main/dm_control/entities/props/duplo/duplo_test.py) (**separation force of real bricks: 6 to 18 N, median 12**) and [code](https://github.com/google-deepmind/dm_control/blob/main/dm_control/entities/props/duplo/__init__.py) (mode about 10 N). Read for its numbers; nothing was copied. It is a good brick; its gripper-side collision shape is a filled box with solid studs, ours is open for everything.
- **[B]** Caliper readings by a reader of [Stealing Commas](http://stealingcommas.blogspot.com/2018/07/need-help-accurate-and-reasonably.html), July 5, 2018: height 19.15, with studs 23.7, stud 9.4, tube 13.5 outside (he is not sure of it), 10.7 to 11.25 inside.
- **[C]** [EduTech Wiki](https://edutechwiki.unige.ch/en/Doblo_factory): 9.38, 6.44, 13.48, 10.73 mm. The page did not open; the numbers are from a search excerpt. Used only for the bore of the studs, which is only in the picture.
- **[D]** Scaled by us from a published photo: tube ends 1.9 mm inside the edge, walls 1.45, rib 1.0 to 1.1.
- **[E]** 8 mm size: C. Bartneck, [dimensioned drawing](https://www.bartneck.de/wp-content/uploads/2019/04/lego-2x4-brick-dimensions-measurements-3001.pdf), March 27, 2019, sheet 1.
- **[F]** 8 mm size: [LDraw file format](https://www.ldraw.org/article/218.html), units: pitch 8.0, height 9.6, stud 4.8 wide and 1.6 high.
- Clutch, 8 mm size: Wang, LaCombe and Rogers, [ASEE 2004](https://peer.asee.org/using-lego-bricks-to-conduct-engineering-experiments.pdf), fig. 11, p. 9.1380.10: a pair of 2x2 bricks parts at about 5.3 N (read off the plot, one sample); doubled here for eight studs. For comparison, Liu et al., [StableLego](https://arxiv.org/abs/2402.10711), p. 4: friction capacity 0.98 N per contact point; the same paper, table I: a 2x4 weighs 2.16 g. This shape at 1.05 g/cm3 comes to 2.28 g.
- Clutch friction 0.2: [BrickSim](https://arxiv.org/abs/2603.16853), p. 6.

## Estimated or chosen

- **Pads:** width 25 mm, squeeze 20 N, spring 0.4 N/mm, one stiff plate on one spring with a stop. Travel 12.9 mm is an assumption, 0.2 mm from the switch. The pinch force is the spring times 12.7 mm: 1.6 N at 0.1 N/mm, 9.6 N at 0.8. A real soft finger also bends away and turns, which is not modelled here.
- Press-on force: no published measurement found. The ramp moves it between 1.04 and 1.4 times the pull-off, not further: ribs and tubes meet the studs one after the other.
- Mass of the 16 mm brick, 13.05 g: volume times 1.05 g/cm3.
- Interference 0.09 mm: chosen so that the tube comes out at the published 13.4 mm.
- Friction: brick on brick 0.35 [A]; pad on brick 0.30, 0.45, 0.60. Above 0.79 (25/31.8) stiff pads wedge the brick on two corners, whatever its shape; those runs were left out.

## Not solved, not tested

- **8 mm size in OvPhysX:** it holds, but pressing it on did not seat it below 60 N at 500 Hz. So there is no `.usda` of it.
- OvPhysX gives 11.4 N where 10 N was asked, after one correction of the stiffness (`KCAL` in `stud_brick.py`).
- The studs are solid in the collision shape; their bore is in the picture only. Edges are sharp, walls do not bend.
- Isaac Sim, Isaac Lab, a GPU, thousands of parallel environments, and policies were not tried. Neither was a pad made of many small springs.
