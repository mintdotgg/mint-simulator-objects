# Loading a camshaft: a tray, a part and a conveyor fixture

![A robot arm lifts a camshaft out of a tray of eight, turns to a conveyor and sets it down in a fixture](camshaft_loading.webp)

A common job for a robot in an engine plant: take a camshaft from a tightly packed tray and set it down in a fixture on the conveyor. Placed well, it drops in.
Placed 2.5 mm too far along, it sits on the stop and is wedged. Here are the three parts, with the numbers.

The sizes are general ones of a small four-cylinder engine. They are not a customer's drawing.

| Part | Size and mass | What it is |
| --- | --- | --- |
| [`camshaft_i4`](camshaft_i4) | 431 mm long, 1.95 kg | Unfinished camshaft: turned journals, eight lobes in the firing order 1-3-4-2 |
| [`camshaft_tray_8`](camshaft_tray_8) | 462 × 562 × 84 mm, 3.7 kg | Eight open slots, 64 mm apart, with 0.7 mm of room on each side of a journal |
| [`camshaft_fixture`](camshaft_fixture) | 480 × 200 × 105 mm, 7.2 kg | Two cradles with 0.5 mm of room on each side, and two plates that hold the hub with 1 mm of play |

Each part comes as MJCF, URDF and GLB. The `_drake.urdf` files also carry Drake's own contact properties: compliant hydroelastic contact, friction for each surface,
and convex hulls declared as such. Collision shapes are cylinders, boxes and convex hulls. Masses follow from the volume and the material.

## What was measured

| | MuJoCo | Drake |
| --- | --- | --- |
| Eight shafts in the tray, height error of the worst journal | 0.01 mm | 0.22 mm |
| Movement in 3 s at rest | under 0.001 mm | under 0.001 mm |
| One shaft lifted out: how far its neighbours move | under 0.001 mm | not tested |
| Set down straight, height error of the worse end | 0.01 mm | 0.18 mm |
| Too far along by | seated up to 1 mm, wedged from 1.5 mm | seated up to 2 mm, wedged from 2.5 mm |
| Off to one side by up to 5 mm | seated: the round journals centre themselves | seated |

In both, the same soft hand lowers the shaft at 20 mm/s and lets go. It gives way by 1 mm for every 2 N. All 11 checks pass in MuJoCo 4.2 and all 5 in Drake 1.60;
every value is in [`tests_job_mujoco.json`](tests_job_mujoco.json) and [`tests_job_drake.json`](tests_job_drake.json).
These three parts have not been tested in Isaac Sim yet, so there is no USD file here.

## Run it

```bash
pip install mujoco mink daqp imageio imageio-ffmpeg drake
git clone --depth 1 https://github.com/google-deepmind/mujoco_menagerie
MUJOCO_GL=egl python load_demo.py load     # the film above
python test_job.py mujoco .                # the table, about a minute
python test_job.py drake .
```

In the film the poses are scripted and the contacts are ordinary MuJoCo contacts; nothing is attached or moved by hand. The arm sags a little under the shaft, so it
checks once where the part really hangs and corrects that before it lowers it. The robot is the Franka Panda from
[MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie).

Free for anything, including commercial work ([CC0](../../LICENSE)).

**Your own part, tray and fixture?** Send CAD, drawings or photos: [mint.gg/made-to-order](https://mint.gg/made-to-order?ref=github-camshaft).
