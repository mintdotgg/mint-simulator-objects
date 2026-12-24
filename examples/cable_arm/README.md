# 1U cable management arm, with a check that tells a fitted arm from one that only looks fitted

A simulated 1U cable management arm with its two rail tabs, support bar, stop bracket and the server's rear, in which the benchmark task "Fit a server's cable management arm to its rails
and support bar" can really be done: clips snap on and hold, the bar locks, the stop bracket is pressed and turned, and the server slides 600 mm with the arm following.
`success.py` reads the state and scores it by the task's own rules, and refuses six endings that look finished or nearly so.

**CC0 1.0 (public domain).** Everything here was written for this sample; nothing was copied from another repository.

![the arm, two endings that look alike, and what the check sees](cable_arm.png)

## Run it

```
pip install mujoco numpy scipy matplotlib usd-core
python cable_arm.py             # writes cable_arm.xml (MuJoCo) and cable_arm.usda (Isaac Sim, Isaac Lab)
python test_cable_arm.py        # 70 tests, about a minute on two cores; one part: python test_cable_arm.py clips
python scripted_run.py 3        # one randomized trial with two grippers, step by step
python endings.py               # what the check says about each ending, and what happens in use
python test_physx.py            # the USD file in PhysX on the CPU; needs its own environment, see the head of the file
```

`cable_arm.xml` loads by itself. Its keyframes are `start` (bar swung out), `task` (the task's published start) and `finished`. Every number stands once, in `cable_arm.py`:
`cable_arm.mjcf(hinge_drag=0.05, arm_kg=0.85)` gives you a variant.

## What was tested (simulated in MuJoCo 4.2; forces read at 0.2 ms steps, long runs at 0.4 ms; all values in `tests.json`)

| | value |
|---|---|
| Push until the outer / inner clip snaps on | 21.6 N / 26.8 N |
| Stated hold of a clip 50 N, pulled with 100 N: it gives | 0.4 mm, which is its play |
| Fingertip on the yellow tab that frees the catch | 15 N, then a 10 N pull takes the clip off |
| Clip pushed on but stopped 2 mm short | a 10 N pull takes it off |
| Hand 1 mm off to the side or in height | the inner clip still snaps on |
| Hinge drag, set to 0.10 N m, three hinges | stay at 95 % of it, turn at 105 % |
| Support bar | 9 N to swing in and lock; gives 0.5 mm at 100 N |
| Stop bracket | 7.5 N to press down; locked, 20 N at its end moves it 2 mm |
| Server out 600 mm and back | both clips stay on, no hinge reaches its stop, deepest overlap 0.006 mm, at most 15 N |
| Two grippers, start to finish | 10 of 10 randomized trials reach score 1, in 29 s of the task's 60 s |
| The same script at drag 0.02 and 0.25 N m, clip friction 0.1 and 0.3, 0.85 kg, and from the published start | score 1 each time |
| Stop bracket left shut (wrong order) | the arm stops 12.7 mm short, score 0 |
| Time step | the clips latch and hold 100 N up to 1 ms; at 2 ms they jam |

The grippers touch the parts only through contact (at most 45 N sideways, 30 N per finger). They know the rack's drawing with a random error of about 0.5 mm and look at the arm twice.
Randomized: start of the arm (4 mm, 1.5 and 2 degrees), bar, those errors, hinge drag, catch spring, friction, weight, rail drag.

### The USD file in PhysX

The USD was run in PhysX (ovphysx 0.8.1, CPU) in its start pose, fitted, and with the outer clip 22 mm open, read through link tensors and judged by the same `success.py`; the values for 1000 steps a second are in `tests_physx.json`.

| | MuJoCo | PhysX, 500 / 1000 / 2000 steps a second |
|---|---|---|
| `cable_arm.usda` as it is, left alone for 1 s: largest movement of a part | | 0.1 / 0.2 / 0.4 mm |
| Fitted arm left alone for 1 s | score 1 | score 1 at all three |
| Push until the outer clip snaps on | 21.6 N | 23.2 / 23.0 / 22.9 N |
| Pulled with 100 N: it gives | 0.4 mm | 0.4 mm at all three |
| Server out 600 mm and back in 3 s each way | score 1, at most 15 N | score 1, at most 15 N, at all three |
| The same faster (2.4 s) and slower (3.8 s) | | score 1 at all three, at most 19 N |

PhysX showed two weak spots that MuJoCo had hidden, both now repaired in the geometry: the sliding arm caught at a flush seam between bar and foot, and the bar's stop did nothing,
because in PhysX parts joined by a joint never touch.

Two articulations, `fixture` and `arm`, with plain UsdPhysics joints and drives. Springs press with a steady force, because importers treat a spring target beyond a joint's stop differently.
The server's front latches are a fixed joint: switch it off, or write the file with `cable_arm.usd(path, latches=False)`, before you pull the server.

## The check

`steps(S)` needs only the world poses of twelve parts, so it does not depend on MuJoCo. `score(S)` gives 1, 2/3, 1/3 or 0 as in the task's `task.json`; `Trial` adds the rules over time (fell off the bench,
hands 30 mm clear, nothing moving for 1 s); `slide_test` pulls the server. All limits stand at the top of the file, each with its reason.

| Ending | Score | Published rules alone | In use |
|---|---|---|---|
| everything fitted | 1 | 1 | the arm follows the server |
| inner clip 1.3 mm short, catch on top of the tooth | 1/3 | 1/3 | 15 N moves it 7 mm back |
| outer clip 1.3 mm short, catch on top of the tooth | 1/3 | 1/3 | 15 N moves it 22 mm back |
| arm upside down, hinge end on the bar, clip end on the rails | 0 | 0 | the server slides out without it |
| a gripper still holds the arm | 0 | 0 | nobody knows whether it stays |
| **support bar 5 mm short, plunger still down** | **1/3** | **1** | 10 N swings the bar away |
| **stop bracket 8 degrees from shut, not sprung up** | **2/3** | **1** | 3 N swings it open |

The last two cannot happen in the published scene, where the bar is fixed and the stop bracket is a two-position detent. On the real kit, as its guide describes it, they could. The outer clip that stays short was not invented:
an early version of our own script ended that way, 0.3 mm short, because the hand pushed too near the elbow.

`test_physx.py` shows how to feed it from PhysX link poses (`ARTICULATION_LINK_POSE`), the same tensors that Isaac Lab reads.

## What differs from the published scene, and why

- **The clip brackets are hinged on the arm.** The maker's guide has you "rotate the CMA mounting brackets by 180 degrees" (page 4). Without those hinges the server cannot slide out.
- **The catch is in the clip**, with a finger tab, as the task's README says it is on the real kit; the tooth on the tab is fixed.
- **The stop bracket is pressed down and turned** (guide, page 6; that it springs up into a lock is our reading). **The support bar** hangs on its pin and is swung in (page 5); it can also start in place.
- **The server slides, and its front latches matter.** Closed, they hold it in. Open, the push on the inner clip (27 N) slides the whole server out, because its rails drag only a few newtons.
- **The arm weighs 1.10 kg, not 0.85.** See below.

## Sources

- Sizes marked [T] in `cable_arm.py`: the task's `task.json`; marked [G]: the plain numbers in its `fixture/geometry.json`.
  https://github.com/robocurve/benchmark-tasks/tree/main/tasks/fit-the-cable-management-arm-to-its-rails (read December 24, 2026). The repository has no license file; the task's README names MIT for its code and
  CC BY 4.0 for its scene geometry. Only sizes were used, no code, shapes or files.
- How the parts work: Lenovo, CMA Installation Guide, SP47A24965, third edition, pages 4 to 6. https://pubs.lenovo.com/sr630/cma_installation_guide.pdf
- Weight of real 1U arms: HPE P26489-B21, 2.43 lb = 1.10 kg (https://www.globalonetechnology.com/p26489-b21.htm); RackSolutions 1UCMA-137, "approximate" 2.50 lb = 1.13 kg
  (https://www.dovetechnow.com/rack-solutions-1u-cable-management-arm-cable-management-arm-1u-rack-height-19-panel-width--5). Both are shop pages and do not say whether packaging is included.
- Clip forces, by comparison with clips for sheet edges: HellermannTyton names "a maximum insertion force of only 30 N" for one series and about 50 to 150 N as the usual range of push-on and pull-off forces.
  https://www.hellermanntyton.co.uk/competences/cable-clips-for-edges
- Upper bound for the hinge drag: the smallest hinge of a series made to stay where it is put gives at most 0.25 N m. Southco E6 with adjustable torque, page 2. https://media.southco.com/media/static/Literature/e6-at.en.pdf
- Server: ThinkSystem SR630, 11.9 to 18.8 kg; we use the middle. https://lenovopress.lenovo.com/lp1049-thinksystem-sr630-server-xeon-sp-gen-2

## Estimated, not published

- Hinge drag: 0.10 N m, plausible 0.02 (a 6 mm pin that only carries the basket) to 0.25.
- Clip: spring, friction, 50 N of stated hold, shape of bracket, catch and mouth. We found no maker who publishes these for a cable arm.
- Inner shapes of the baskets, how the weight is split, the drag of the rails (6 N, plausible 2 to 15), and the springs of the bar's plunger and of the stop bracket.
- The bar's plunger is our design: the guide shows a bracket that pushes onto the rail, without a drawing of its lock. Putting its pin into the rail is not simulated, the pin starts in its slot.

## Not tested

- **No real part was measured, and nothing was compared with a real kit.**
- **Isaac Sim itself was not started, and the two grippers have not run in PhysX.** The clip test and the slide have, see above.
- No cables, as in the maker's order. No robot arms behind the grippers: reach and collisions of a robot are open. The script is a proof that the task can be done, not a policy.
