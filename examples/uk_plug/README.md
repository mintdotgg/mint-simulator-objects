# A UK mains plug and socket with safety shutters, and how far off the hand may be

![Top left: a black three-pin plug in front of a white wall socket. Top right: a cut through both half way in; the long earth pin pushes the shutter plate down. Bottom left: the force on the way in and out. Bottom right: the largest error at which the plug still goes in, for a soft and a stiff hand](uk_plug.png)

A UK three-pin plug (type G) and a single wall socket for contact-rich insertion: the long earth pin pushes the safety shutters open, then six sprung contacts grip the pins, all by contact alone.
A new plug and socket can be drawn at random from the whole range that BS 1363 allows, and one line says how many millimetres are left to go.

**This is a simulation object, not an electrical product. Never make a real plug or socket from it.**

```bash
pip install mujoco numpy
python -m mujoco.viewer --mjcf=uk_plug.xml        # the plug lies on a table in front of the socket
python -m mujoco.viewer --mjcf=uk_plug_hand.xml   # a soft hand holds it 40 mm in front of the socket; its slider pushes it in
python -m mujoco.viewer --mjcf=uk_plug_in.xml     # plugged in
python test_uk_plug.py                            # the checks below, about 15 seconds
python tolerance.py                               # the two tables on errors, about 10 minutes on 3 cores
```

## Is it in?

```python
import uk_plug as U
U.status(m, d)       # MuJoCo: "IN: 0.0 mm left, shutters 99 % open, touching earth, line, neutral"
U.left_mm(p, R)      # any simulator: place (mm) and rotation of the plug in the frame of the socket
xml = U.mjcf(size=U.random_plug(rng), holes=U.random_socket(rng), **U.random_forces(rng))
```

`left_mm` counts the pin that is farthest from its place. It has no jumps, so it can serve as a reward: 0 when the plug is in, 1.1 when it was stopped 1 mm short, 38 when it stands upside down in front of the socket.

## How far off may the hand be?

Suppose the hand goes in a straight line to where somebody *thinks* the socket is. An error shifts that place, or turns it about the middle of the socket's face, and the plug follows the wrong path with at most 80 N.
The table gives the largest error up to which at least 95 of 100 tries end fully in (less than 0.5 mm left). Every try has another plug and socket from the allowed range, other friction, springs and speed (20 to 60 mm/s),
and small errors in all other directions, up to 0.2 mm and 0.3°.

| Error | Soft hand: 200 N/m, 10 N m/rad | Stiff hand: 20,000 N/m, 300 N m/rad |
| --- | --- | --- |
| Sideways | 1.3 mm | 1.3 mm |
| Up / down | 1.0 / 1.1 mm | 1.0 / 1.1 mm |
| Top leaning in / foot leaning in | 4.0 / 5.5° | 0.75 / 1.0° |
| Turned sideways | 5.5° | 0.75° |
| Rolled about the way in | 3.0° | 1.0° |
| Side force on the socket at 1.3 mm sideways | 0.3 N | 20 N |

All directions at once, each drawn at random up to the limit in the first row, 200 tries each:

| Fully in | 0.5 mm, 1° | 1 mm, 1° | 1 mm, 2° | 1 mm, 3° | 1.5 mm, 5° |
| --- | --- | --- | --- | --- | --- |
| Soft hand | 100 % | 100 % | 100 % | 99 % | 60 % |
| Stiff hand | 83 % | 83 % | 14 % | 4 % | 0 % |
| Stiff hand, less than 2 mm left | 100 % | 100 % | 70 % | 38 % | 7 % |

- **Shifted, the pin ends decide, not the hand.** The earth pin arrives first. Its end is 1.2 to 2.0 mm thick and its hole 4.6 to 4.8 mm wide, so it finds the hole when it is off by less than 1.3 to 1.8 mm. No spring changes that.
- **Turned, the hand decides.** The socket can straighten a plug that hangs softly. A stiff hand holds it crooked: often the pins are in their holes, but one edge of the plug stands off by 0.5 to 2 mm. That is why the last row differs so much from the one above it.
- The soft values are the defaults of the [Cartesian impedance example of franka_ros](https://github.com/frankaemika/franka_ros/blob/develop/franka_example_controllers/cfg/compliance_param.cfg). The stiff ones are our stand-in for an arm in position control.

## What was tested

MuJoCo 4.2, time step 0.2 ms, plug and socket of middle size.

| | Value |
| --- | --- |
| Largest push on the way in, 2.5 mm before the end | 41 N |
| Pull that takes it out | 25.6 N; allowed are at most 36 N |
| Force that opens the shutters | 7.2 N |
| Order going in and coming out | earth touches 3.9 mm before line and neutral, and lets go 3.9 mm after them |
| Left alone, then pulled at 10 N | moves 0.06 mm |
| Thickest plug in the tightest socket; thinnest plug in the widest | both go in and come out, with 26.6 and 24.7 N |
| 30 random plugs, sockets and forces, lined up | 30 of 30 go in; push 19 to 59 N, pull 14 to 36 N |
| **Line and neutral pins without the earth pin, pushed with 83 N,** twice the push above | the shutters do not move, the pins stop at them |
| The same looking down by 3°; dragged down with 80 N | the shutters move 0.18 and 0.34 mm; they overlap the holes by 0.75 mm |
| **Upside down,** 83 N | nothing goes in |
| Upside down with the earth pin in its own hole, 83 N | stops 17.7 mm short; the shutters open a slit of 0.35 mm in holes 4.7 mm high |
| **Stopped 5.0, 1.0 and 0.6 mm short** and let go | it stays there; `left_mm` says 5.1, 1.1 and 0.7, `status` says NOT IN |
| Held between two pads by friction alone, 70 N | goes in and comes out, slides 0.02 mm in the pads |
| 5 mm to the side, pressed on with 6 N and moved across | the earth pin drops into its hole at 1,000 N/m; at 200 N/m friction holds it where it is |

**Time step.** In MuJoCo push and pull change by 3.5 % at most up to a step of 2 ms; from 3 ms on they are wrong.

**Other engines.** `test_warp.py` runs ten sockets with ten different errors in one MuJoCo Warp batch: the same seven go in and the same three stay out, with the same push to 0.1 N.
`test_physx.py` runs `uk_plug.usda` in PhysX: 42.7 N in and 25.7 N out at 500 steps a second. Use at least 240 a second; at 120 the forces are three times too high.
The ramp under the earth hole is a sloped plate with a round nose because of PhysX: as a convex wedge it worked in MuJoCo, but PhysX rebuilt its narrow crest as a sharp edge and the pin got caught on it.

## Sizes

| | Here | Allowed | Where it is printed |
| --- | --- | --- | --- |
| Line and neutral pins: width, thickness, length | 6.35, 3.98, 17.7 mm | 6.22 to 6.48, 3.90 to 4.05, 17.2 to 18.2 | [1] p. 10, [2] p. 8, [3] p. 9, [6] p. 17 |
| Earth pin: height, thickness, length | 7.93, 3.98, 22.7 mm | 7.80 to 8.05, 3.90 to 4.05, 22.23 to 23.23 | the same four |
| Earth pin above the others; the others to the side of it | 22.23; 11.12 mm | 22.10 to 22.36; 11.05 to 11.18 | [1] p. 10, [2] p. 8, [3] p. 9 |
| Pin ends: length of the chamfer, thickness left, angle on the wide sides | 1.6 mm, 1.6 mm, 60° | 1.35 to 1.85, 1.2 to 2.0, 58 to 62° | [1] p. 10 and 11, [2] p. 8, 10 and 11, [3] p. 9 and 10 |
| Insulated sleeves on line and neutral | 9.0 mm | at most 9.5 | [1] [2] [3]; they measured 8.7 to 9.2 |
| Body: half width; top edge over the line pins | 24.4; 33.9 mm | at most 25.37; at most 34.6 | [2] p. 8 and drawing p. 11 |
| Holes: line and neutral; earth | 7.1 × 4.7; 4.6 × 8.6 mm | at most 7.2 × 4.8; 4.8 × 8.8 | [4] p. 10, [5] p. 13; ours are the ones measured in [4] |
| Line and neutral contacts behind the face: first touch, full grip | 12.1, 14.8 mm | first touch 9.6 to 12.2 | [7], one real socket; at least 9.6 also in [4] p. 10 and [5] p. 12 |
| Face plate; fixing screws, middle to middle | 86; 60.3 mm | at least 82.5; 60.3 ± 0.2 | [4] p. 11, [5] p. 13 and 14 |
| Pull that takes the plug out | 25.6 N | at most 36 N | [4] p. 21, [5] p. 28, clause 13.8; that real socket stayed under 30 N |
| Weight of the plug | 75 g | real ones 45 to 100 g without the cord | [6] p. 10 |
| Shutters: the lower surface of the earth pin presses a cam that pushes them down | | "the most common method" | [6] p. 7 |

The model takes the middle of each range, `random_plug()` and `random_socket()` draw from all of it. We did not use the standard itself, which BSI sells; these public papers quote its limits (page numbers are those of the PDF):
[1] [GlobTek plug R-UK-3, report WTX23D10218935Z002](https://www.globtek.info/certs/R-Blades/R-UK-3%20WTX23D10218935Z002-Report%E6%AD%A3%E6%9C%AC_exp_1931.pdf) ·
[2] [plug report SP2207110P01](https://m.media-amazon.com/images/I/81WHNKZzftL.pdf) ·
[3] [plug report ATSP211209711](https://m.media-amazon.com/images/I/A1t8o-Y4CtL.pdf) ·
[4] [Legrand socket, report ARLI-ESH-P25061450](https://assets.legrand.com/pim/Certif/LGHJKTBFRA.PDF) ·
[5] [Legrand socket, report 200302309SHA-001](https://assets.legrand.com/general/mediagrp/certif/lgqsazgzll.pdf) ·
[6] [FatallyFlawed, submission to the IET](https://www.fatallyflawed.org.uk/IET_submission.pdf) ·
[7] [FatallyFlawed, references](https://www.fatallyflawed.org.uk/html/references.html).

## Estimated

- **Forces.** The 25 N pull is our choice under the 36 N limit (`pull_N`). The push follows from it; we found no published value to compare it with. Friction (0.25 on the pins, 0.20 on the ramp) is typical, not measured.
- **Shutters.** How deep they lie, how thick they are, their 5.6 mm of travel, the 57° ramp and the spring (2 N shut, 3 N open). The mechanism is the common one, the sizes are ours.
- **Contacts.** Each is a round bar on one spring. The earth contact grips 16 mm behind the face, so that it touches first.
- **Shape of the body and its grip,** 30 mm wide with flat, parallel sides, and the thickness of the plate.

## Not modelled, not tested

- No real plug, socket or robot was measured. The stiff hand is our stand-in for an arm in position control.
- The holes have sharp edges. Real ones are slightly rounded, so a real socket should forgive a little more.
- The shutters run on a straight guide: they cannot tilt or jam. Sockets whose shutters need two or three pins are not covered.
- The cord is a stiff stub, there is no switch, pins do not bend, and there is nothing electrical.
- `uk_plug.usda` was tested in PhysX, the engine of Isaac Sim, but not in Isaac Sim itself. MuJoCo Warp and PhysX ran on a CPU, not on a GPU.

## Files

`uk_plug.py` makes everything from the numbers at its top. `uk_plug.xml`, `uk_plug_hand.xml` and `uk_plug_in.xml` are MJCF, `uk_plug.usda` is USD (metres, Z up): reference `/uk_plug` to leave its physics scene out; the socket is an articulation with the joints
`shutter_joint`, `earth_a_joint` and so on, the plug a rigid body. `hand.py` holds the two hands and a two-finger gripper, `test_uk_plug.py`, `test_physx.py`, `test_warp.py` and `tolerance.py` repeat every number here and write the `.json` files, `picture.py` draws the picture.

CC0: use it for anything, no credit needed.
