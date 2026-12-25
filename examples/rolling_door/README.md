# A rolling steel door for every opening in your scan

Give the width and height of an opening in the wall and get a rolling service door that runs: a USD file for Isaac Sim and an MJCF file for MuJoCo. A table of ten openings becomes ten doors in 2.5 seconds. For scanned buildings in which a robot has to open a shutter, wait for it, or fit through under it.

![Ten rolling doors of different sizes in two walls, each open to another height, with the size of its opening below](rolling_door.png)

```bash
pip install numpy usd-core mujoco
python make_door.py --width 3048 --height 3048                 # rolling_door.usda and rolling_door.xml, millimetres
python make_door.py --table doors.csv --out built              # one door per line of the table
python make_door.py --table doors.csv --out built --test       # the same, and every door goes through the 24 checks below (10 seconds)
python -m mujoco.viewer --mjcf=rolling_door.xml
```

**Place it:** the origin is the middle of the opening, on the floor, in the face of the wall; the coil is on the -Y side. Reference the file at that point. No scaling, the sizes are real.
**Move it:** one joint, `door`, from 0 (shut) to the height of the opening (open), in metres. Everything else follows.
**Options:** `--mount jambs` puts the door inside the opening, `--operate push | chain | motor`, `--slat`, `--open 0.4` starts it part open, `--spring broken` lets the curtain fall (a 3 m door is shut after 0.9 s, at 3.8 m/s). A size that the maker does not build is refused, with the reason.

## Why it does not have sixty hinges

A real curtain leaves its guides and winds onto a barrel. Slat by slat that is some sixty hinges and hundreds of contacts per door. Here one sliding joint carries the curtain, and the solid curtain is a stack of thin panels that slide behind the lintel, each at a fixed share of the speed. So there is no gap at any height, nothing sticks out of the hood, and it needs no script: the shares are mimic joints in PhysX and joint equalities in MuJoCo. The slats that you see run with the bar at full speed, and the barrel turns as far as the curtain really winds.

## What it does under load

Five sizes from 1.2 x 2.1 m to 6.1 x 4.9 m, three seeds each. Largest value of all runs.

| Check | Need | MuJoCo 4.2.0 | PhysX, 60 steps a second |
|---|---|---|---|
| Opens and closes by hand at the handle | 110 N ([UFGS 08 33 23](https://www.wbdg.org/dod/ufgs/ufgs-08-33-23)) | 100 N | 106 N |
| Opens and closes with the hand chain | 156 N (the same) | 134 N | 146 N |
| Closing on a pallet or a robot: force at contact | 400 N (EN 12453) | 375 N | 370 N |
| Taken away, it closes | 5 mm | 0 mm | 0 mm |
| Left anywhere, it stays | 1 mm in 5 s | 0.1 mm | 0.0 mm |
| Wind of 958 Pa, both sides: leaves its guides by | 1 mm | 0 mm | 0 mm |
| A 150 kg cart at 1 m/s: goes into the curtain by | 10 mm | 0 mm | 0 mm |
| Open: a box 10 mm smaller than the clear opening | passes | passes | passes |
| Steps per second, one core | | 86,000 to 122,000 (2 ms) | about 6,400 |

24 of 24 checks pass in MuJoCo (`python test_rolling_door.py`, 360 runs), 20 of 20 in PhysX (`python test_usd.py`, 330 runs; needs `pip install ovphysx physx-usd-schemas newton-usd-schemas`, not Isaac Sim).

## The ten doors above

| Opening, mm | Mounting | Moved by | Clear opening, mm | Room above the lintel, mm | Curtain, kg |
|---|---|---|---|---|---|
| 1219 x 2134 | on the wall | hand | 1219 x 2134 | 432 | 50 |
| 2134 x 2438 | between the jambs | hand | **1829 x 2006** | 0 | 67 |
| 2438 x 2438 | on the wall | hand | 2438 x 2438 | 432 | 100 |
| 2743 x 3048 | on the wall | hand chain | 2743 x 3048 | 533 | 150 |
| 3048 x 3048 | on the wall | hand chain | 3048 x 3048 | 432 | 149 |
| 3658 x 3353 | between the jambs | hand chain | **3328 x 2870** | 0 | 155 |
| 3658 x 4267 | on the wall | motor | 3658 x 4267 | 533 | 267 |
| 4267 x 4267 | between the jambs | hand chain | **3937 x 3734** | 0 | 255 |
| 4877 x 4877 | on the wall | hand chain | 4877 x 4877 | 584 | 404 |
| 6096 x 4877 | on the wall | motor | 6096 x 4877 | 584 | 586 |

A scan gives the hole in the wall. A door between the jambs takes 305 to 330 mm of its width and 430 to 530 mm of its height, which decides what still drives through.

## A trap in PhysX, also for your own doors

`physxMimicJoint:rotX:gearing` counts in degrees as soon as the following joint turns. A wheel tied to a slider needs **degrees** per metre. With radians nothing complains: in our first version the barrel turned 28 degrees instead of 4.5 turns, pulling the chain moved nothing, and the simulation ran three times slower. `test_usd.py` now checks it.

## Where the numbers come from

- Slats, gauges, clearances, bottom bar, motor speed: brochure of a [rolling service door](https://www.theoverheaddoorco.com/wp-content/uploads/2026/08/rolling-service-door-system-brochure.pdf), 24 pages; we have no connection to its maker. Forces, barrel, guides: US federal guide specification UFGS 08 33 23. Contact force: EN 12453, as quoted in DHF TS 013-1.
- **Estimated**, each one a parameter at the top of `rolling_door.py`: friction (4.5 % of the hanging weight plus 10 N), damping, stiffness of the rubber edge, how the bar gives way when it meets something, friction coefficients.
- **Not tested:** no real door was measured. The USD files ran in PhysX, the engine of Isaac Sim, through `ovphysx` 0.8.1, not in Isaac Sim itself; NVIDIA's asset validator 1.18 has no findings. Fire doors, insulated slats and openings over 9.1 x 8.6 m are not covered. The hand chain is a picture: pull it with a torque on `chain_wheel`.

## Files

`rolling_door.py` the generator, `make_door.py` the command line, `doors.csv` the ten openings, `rolling_door.usdc` and `rolling_door.xml` one door of 3048 x 3048 mm, `test_rolling_door.py`, `test_usd.py` and `px.py` the tests, `tests.json`, `tests_usd.json` and `table.md` what they gave.

CC0, use it for anything. This is a simulation object, not a design for a real door. Made by [mint.gg](https://mint.gg).
