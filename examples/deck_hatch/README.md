# A deck hatch with a handwheel, three dogs and a counterbalanced lid

![Left: the hatch closed, with its red handwheel. Right: open, with the three dogs under the lid](deck_hatch.png)

Clear opening 600 x 600 mm. The handwheel turns 120 degrees and pulls three dogs out from under their strikers. Then the lid swings up and stays open.

```bash
pip install mujoco
python -m mujoco.viewer --mjcf=deck_hatch.xml
```

Measured in MuJoCo 4.2:

| | |
| --- | --- |
| Dogs in, 600 N at the grip | stays shut (0.05 degrees) |
| Torque to turn the wheel | 3.7 N m |
| Largest grip force while opening in 4 s | 98 N |
| The same without the counterbalance (`spring=0`) | 246 N |
| Upward force needed at standstill, by lid angle | 72 N at 0, 89 N at 20, 81 N at 40, 54 N at 60, 14 N at 80 degrees |
| Let go when open | stays open |
| Closed and locked again | holds 600 N again |

Lid mass, wheel friction, hinge friction, damping and spring are parameters of `hatch.mjcf(...)`, so training can vary them. Each dog has the mass and inertia of the solid steel bar it is, 0.25 kg.

**Limits.** General sizes and an assumed lid mass of 37.2 kg, no maker's product and no real hatch measured. There is no gasket. Tested in MuJoCo only. `test_hatch.py` repeats every number.
