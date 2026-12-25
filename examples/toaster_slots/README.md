# A toaster whose slots take a slice that arrives off line

A two-slice toaster and a slice of bread for MuJoCo. In a slot built from plain boxes, one slice in five that is at most 6 mm beside its place and 5 degrees crooked stops on the edge under a push of 5 N, at a friction of 0.1 as at 0.8. In this one at least 99 of 100 go in at every friction. The difference is eight thin rods, and a script prints them for the toaster you already have.

![The toaster with a crooked slice above it, two cuts through a slot, and the share of slices that go in](toaster.png)

```bash
pip install mujoco numpy
python -m mujoco.viewer --mjcf=toaster.xml           # the toaster, a slice, a table
python toaster.py --slots-only --width 36 --length 138 --pitch 54 --depth 82 > slots.xml          # the slots for another toaster, millimetres
python test_toaster.py 1000                          # every number on this page, 21 checks, 1.5 minutes on 16 cores
```

## What stops a slice, and what does not

A hand on six springs carries the slice straight down to where it believes the slot is. It counts as in when it stands within 10 mm of the carriage while the hand still holds it, and the toaster never pushed back with more than 5 N. 1,000 tries per number, light arm (500 N/m, 10 N m/rad).

| Slice is off by up to | Slot and slice | friction 0.1 | 0.3 | 0.5 | 0.8 |
|---|---|---|---|---|---|
| 6 mm across, 8 mm along, 5 degrees leaning, 4 turned | plain boxes | 81 % | 78 % | 77 % | 76 % |
| | plain slot, slice with rods | 99.9 % | 99.9 % | 99.1 % | 96.4 % |
| | **rods on both** | **100 %** | **100 %** | **100 %** | **99.2 %** |
| 10 mm across, 10 mm along, 8 degrees leaning, 6 turned | plain boxes | 44 % | 40 % | 39 % | 38 % |
| | plain slot, slice with rods | 85 % | 77 % | 69 % | 62 % |
| | **rods on both** | **95 %** | **90 %** | **84 %** | **69 %** |

- **Between two square edges friction hardly matters:** the slice stands on the flat top of the box, and there is nothing to slide on.
- **The slice counts more than the slot.** One flat box plus a rod of its own thickness along each of its four edges does most of the work.
- A firmer arm (2,000 N/m, 50 N m/rad) needs more push: 98.6 % or more go in under 10 N, 89 % under 5 N at a friction of 0.8.

## Put it into your own toaster

1. Keep your body and its look. Delete the contact shapes around the openings.
2. Paste the 20 shapes that `--slots-only` prints. Their origin is the middle between the slots, at the height of the rim, slots along X. Each slot has four rods of 5 mm radius along its edges, two sloped plates where the tops of the guide wires bend outwards, two flat plates in place of the wires, and two ends. Set `--cage` to the room between the wires, `--lip` to the radius of the edge.
3. Give the slice five shapes: see `bread()` in `toaster.py`, 8 lines.

Checked with eight other sizes, slots of 28 to 40 mm and 130 to 260 mm: 97.5 % or more under 5 N at a friction of 0.5.

**A trap with soft bread.** Our first slice was soft through a long time constant (`solref="0.03 1.2"`). It slid in well, but when it was let go above the slot instead of carried in, it fell through the 3 mm rack in 3 of 60 tries, and in 41 of 60 from 5 cm higher. Now it is soft through a low impedance and a short time constant (`solref="0.009 2" solimp="0.2 0.8 0.006"`): its edge gives way 1.1, 1.6 and 2.1 mm at 2, 5 and 10 N, and 600 of 600 slices let go up to 15 cm above the rim stand on the rack.

## The rest of the toaster

The lever has its spring and its magnet. Set the actuator `magnet` to 1, press the lever down 58 mm, and it stays; set it to 0, and the slice comes up. Measured in 48 rounds with the toaster loose on the table, friction 0.3 to 0.7, one slice or two:

| | |
|---|---|
| Lever pressed down with | 7.4 N |
| Let go half way | it comes up again |
| Held for 5 s, slice below the rim by | 27 mm |
| Up again after | 0.15 s, the slice hops 6 mm at most |
| Then the slice stands out by | 29 to 32 mm, leaning up to 14 degrees as in a real slot |
| Pulled out with | 0.5 N, and the toaster stays on the table |
| Speed on one core | 21,000 to 33,000 steps of 2 ms a second |

## Where the numbers come from

- **Sizes:** a common two-slice toaster of 250 x 150 x 180 mm with slots of 34 x 135 mm, and a sandwich slice of 114 x 114 x 13 mm. It is not a copy of any product.
- **Estimated**, each one a parameter at the top of `toaster.py`: friction, softness of the bread, spring, damping, magnet, masses. The limit of 5 N is our choice for what a slice takes before it bends.
- **Not tested:** no real toaster and no real bread were measured. MuJoCo 4.2.0 only. The hand is a spring, not a robot, and the slice cannot turn between its fingers as it does in soft ones. The slice is a rigid body with soft contacts; for bread that is a deformable body these shares will differ.

## Files

`toaster.xml` toaster, slice and table; `toaster.py` the generator; `hand.py` the arm; `test_toaster.py` the tests; `tests.json` what they gave; `meshes/` the look.

CC0, use it for anything. Made by [mint.gg](https://mint.gg).
