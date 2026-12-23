# Acceptance criteria for simulation-ready objects

A checklist for anyone who buys or builds objects for Isaac Sim, Isaac Lab or MuJoCo. These are the checks and limits the 33 objects in this
repository had to pass. Use them with any supplier, or change the numbers to fit your robot. CC0, like everything here.

A mesh that looks right is the easy part. An object is ready when its parts move, stop, hold and carry like the real ones, in every simulator you use.

## 1. Write this down before anybody builds

| What | Example |
|---|---|
| What the robot does with it | opens the door by its lever, with one hand, pulling at most 40 N |
| Where the size comes from | CAD, a drawing, or photos with one measured length |
| How exact it must be | 0.2 mm where parts fit into each other, 1 % everywhere else |
| Mass, and who says so | 54.9 kg, from the data sheet; or "estimated from the material" |
| Every part that moves | lever, 0 to 45°, springs back; door, 0 to 100°, stays where you leave it |
| Forces that matter | stays shut at 60 N until the lever turns; the lever needs 24 N at its tip |
| What has to go inside | drawer holds 5 kg while it opens; the cell pocket is a real hole |
| Shapes for contact | boxes, cylinders, capsules and convex hulls only; at most 60 |
| Where it runs | Isaac Sim 6.2 with PhysX on the GPU, 1,024 copies; MuJoCo 4.2 |
| Files | OpenUSD, MJCF, URDF; Z up, metres, front to -Y, origin at the middle of the base |
| Licence | yours to use in products, and to train on |

## 2. Check these when it arrives

| Check | Limit we use |
|---|---|
| Loads with every joint and no warning | 0 warnings |
| Total mass is the ordered one | within 0.2 % |
| Left alone, nothing moves | under 0.5 mm or 0.5 mrad in 3 s (MuJoCo), under 1 in 2 s (Isaac Sim) |
| Stands level, neither sinks nor floats | under 0.5° and 0.5 mm |
| Closed doors, lids and drawers stay closed | under 4 mm or 4 mrad |
| Its own parts do not overlap while they move | under 0.8 mm |
| Every joint moves through its whole range | over 97 % of it |
| Every joint stops at its limit | within 0.3 mm or 0.6°, sprung ones also under twice the force |
| Sprung parts come back, the others stay | within 3 % of the range |
| Latches hold, and let go only when their lever turns | your force, measured on the finished file |
| A load goes along when a drawer opens | shifts less than 50 mm |
| Many copies on one GPU behave like one on the CPU | within 3 % of the range, nothing blows up |
| NVIDIA's validator | `simready-validate`, profile `Robotics-Prop`: passed |

Ask for the measured value next to every limit, not for the word "passed". Ours are in [`tests_mujoco.json`](tests_mujoco.json),
[`tests_isaac.json`](tests_isaac.json) and the other `tests_*.json` files.

## 3. What goes wrong most often

- **A door with a hinge but no latch.** It opens at the first touch, so the robot never learns to use the handle. The bolt has to follow the lever.
- **A drawer with a closed collision box.** It looks open and nothing fits inside. Drop a small box into it.
- **A spring that sags or creeps.** On the GPU, PhysX lets a joint creep when friction only just holds the load. Balance the spring first, then add a little friction.
- **Isaac Sim 6 and sprung joints.** The older `World.reset()` starts a joint at its spring's target, which often lies beyond the stop.
- **URDF loses things.** It has no springs and no surface friction. Drake reads convex hulls from `.obj` but not from `.stl`, PyBullet ignores `<mimic>`.
- **Genesis reads less of an MJCF file** (1.7.0). It leaves out `springref`, so sprung parts hang loose, and tendons, so a lever no longer draws its bolt.
  [One steady force](examples/genesis_springs.py) cures the first.
- **A floor made of one huge box.** PhysX rounds contacts on it. Use a plane.

## 4. Say no in a way that gets it fixed

Send the number of the check, what you measured and what you ordered: "the latch lets go at 38 N, ordered 60 N, Isaac Sim 6.2, GPU". That is enough to repeat it.

---

Mint makes objects to order from CAD, photos or drawings, and delivers them with this list filled in: [mint.gg/made-to-order](https://mint.gg/made-to-order?ref=github-acceptance).
Something missing here? [Open an issue](https://github.com/mintdotgg/mint-simulator-objects/issues/new/choose).
