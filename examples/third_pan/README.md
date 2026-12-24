# A third-size food pan that is really hollow

![Left: the pan with diced pieces in it. Right: the shapes it collides with](third_pan.png)

Simulators usually close a pan into a solid lump, because they collide a mesh as its convex hull. Here 32 thin boxes and one floor plate follow the inside, so food can lie in it.

```bash
pip install mujoco
python -m mujoco.viewer --mjcf=third_pan.xml
```

| Measured in MuJoCo 4.2 | |
| --- | --- |
| Collision surface against the visible inside | 0.24 mm at worst, 0.05 mm on average |
| Holes, 3,000 rays at the walls and 3,000 at the floor | none |
| 320 diced pieces, 12 mm, 0.6 kg, dropped in at random angles | all stay in |
| The deepest a piece sinks into the floor | 0.02 mm |
| Lifted and shaken sideways for 3 s (60 mm at 1.2 Hz) | all stay in |

Files: MJCF, OBJ and USD (`third_pan.usda`, metres, Z up, with mass, friction and the same collision shapes).

**Limits.** The USD opens and holds all 33 shapes, but it was not run in Isaac Sim yet. General sizes of a North American third-size pan, 100 mm deep, 0.7 mm sheet; no maker's product. The rim is square at
its corners in the collision shapes. `test_pan.py` repeats every number.
