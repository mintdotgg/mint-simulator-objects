# A lab drawer that takes its values from a measured one

![Left: a lab drawer, half open. Right: the pull force on a test drawer, before and after fitting](drawer_fit.png)

Record a few pulls of a real drawer: time, how far it is open, and the force at the handle. `fit.py` finds the moving mass, the dry friction and the damping,
and writes them into the simulated drawer (MJCF and URDF).

```bash
pip install numpy scipy mujoco
python fit.py example_pull_1.csv example_pull_2.csv example_pull_3.csv example_pull_4.csv example_pull_5.csv
python -m mujoco.viewer --mjcf=lab_drawer_fitted.xml
```

Tested on 30 simulated drawers whose values were hidden from the fit. Each was pulled five times, recorded at 100 Hz with 0.4 mm and 0.25 N of noise:

| | Typical error (median) | Worst of 30 |
| --- | --- | --- |
| Moving mass | 1.5% | 2.3% |
| Dry friction | 1.0% | 3.1% |
| Damping | 0.9% | 4.5% |
| Force on a sixth pull that the fit had not seen | 0.36 N | 0.86 N |
| The same force before fitting | 10.1 N | 16.9 N |

The hidden drawers were made harder than the model: their friction rises by up to 25% near standstill and wanders by 5% along the way.

**Limits.** No real drawer was measured, and the five example files are simulated too. The end of travel is the farthest the drawer went in your files, so pull it to its stop once. Slides that pull themselves shut
are not covered. The sizes are general, not a maker's product. `test_fit.py` repeats every number, `tests.json` holds them.
