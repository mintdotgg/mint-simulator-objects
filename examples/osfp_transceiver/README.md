# An OSFP transceiver that clicks into its cage

![Left: the module, half way into its cage. Right: the force on the way in and out, against the limits of the specification](osfp.png)

The latch is mechanical, as in the real part: two spring flaps in the cage drop into pockets in the module, and ramps on the pull tab lift them out.
The card edge slides between two sprung contact rows.

```bash
pip install mujoco
python -m mujoco.viewer --mjcf=osfp.xml           # seated
python -m mujoco.viewer --mjcf=osfp_outside.xml   # in front of the port
```

Measured in MuJoCo 4.2, against table 9-1 of the [OSFP Module Specification Rev 5.0](https://osfpmsa.org/assets/pdf/OSFP_Module_Specification_Rev5_0.pdf):

| | Here | Specification |
| --- | --- | --- |
| Force to push it in | 31 N | at most 40 N |
| Force to take it out by the tab | 16 N | at most 30 N |
| Pulled on its body without the tab | holds 125 N and 200 N | at least 125 N |
| Pushed 4 mm too short | not latched, 20 N takes it out | |
| Hand 0.1 mm off sideways, or turned 0.5 degrees | still seats | |

Sizes from figures 3-2, 3-6, 3-22, 3-23, 3-25, 5-4, 5-6, 5-19 and 5-21: module, port, forward stop, latch flap, pocket and release ramps.

**Limits.** Contact pressure, flap spring, friction and mass are our choice, so that the forces come out within the table; no real module was measured. Heat sink, tab and the inside are plain shapes,
both flaps sit at the same height, and there are no EMI fingers and no lead-in at the mouth of the cage. The time step is 0.2 ms, because the latch works in tenths of a millimetre. Tested in MuJoCo only, with one module.
`test_osfp.py` repeats every number.
