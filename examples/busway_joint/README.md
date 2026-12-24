# Joining two hung sections of overhead track busway

![Left: the parts of the joint, seen from below. Right: cross section of the closed joint. Below: how many joints close when section B hangs badly, and the force to press a connector half home](busway_joint.png)

The joint between two hung 3 m sections, built in the order of the maker's manual and only by contact: top coupler, two connector halves that go up through the slot and are pressed sideways into both sections, bottom coupler, 24 set screws.
It answers how far the second section may be off so that the joint still closes, and what a robot feels when it does not.

```bash
pip install mujoco numpy matplotlib
python -m mujoco.viewer --mjcf=busway_joint.xml        # both sections hung, the parts wait beside the joint
python -m mujoco.viewer --mjcf=busway_joint_done.xml   # closed; load its key "tight" to tighten the 24 screws
python test_busway_joint.py                            # 35 checks and all tables below, about a minute on 3 cores
python test_busway_joint.py 5                          # five sets of 100 random tries inside the tolerance
```

## How far may section B be off?

All at once, either way: **1 mm in height, 2 mm sideways, 0.5° of tilt, roll and turn, 0 to 3 mm of gap: 493 of 500 joints close** (five sets of 100 random tries: 98, 97, 100, 98, 100). The seven others all stop at the bottom coupler. With the worst of these 1 to 2.5 times as far off: 61 of 100.
These limits come from how the parts fit, and the fit is partly estimated (see below). They show which step decides, and by how much; for the limits of your busway, put in your own measured sizes.

One direction at a time, the largest that still works. Section B hangs free on its two rods; a coupler is pushed with at most 150 N:

| Section B is | Top coupler goes over | ... and at the end the bottom coupler too | Connector alone, no coupler |
| --- | --- | --- | --- |
| too high | 1.5 mm | 1.4 mm | 5.1 mm |
| too low | 2.6 mm | 2.6 mm | 5.2 mm |
| off sideways | 3.8 mm | 3.8 mm | 7.9 mm |
| tilted along its length | 1.2° | 1.2° | 2.7° |
| rolled about its length | 2.2° | **0.75°** | 4.4° |
| turned in plan | 1.6° | 1.5° | 0.9° |
| away from section A | no limit up to 20 mm | no limit up to 20 mm | no limit up to 20 mm |

| Force | |
| --- | --- |
| Top coupler over the joint, section B in line / 1 mm too high / 1.5 mm too high | 21 N / 24 N / 124 N |
| The same, 1 mm / 2 mm off sideways | 23 N / 150 N for a moment |
| Connector half pressed straight home: first / second | 639 N / 547 N |
| Connector half after a coupler that went over, all offsets except 2° of roll | 593 to 725 N |
| With the lever tool, four turns: hand at the end of its 300 mm lever, first / second half | 31 N / 40 N |

## What a robot can take from it

1. **Align for the top coupler, not for the connector.** The rounding at the ends of the coupler decides: 1 mm of rounding gives 0.75 mm of height, 2 mm gives 1.5 mm, 3 mm gives 2.2 mm. In this direction, section B too high, the play on the rail (0.3, 0.5 or 0.8 mm) hardly matters.
2. **A twist shows only at the last step.** The top coupler passes over 2.2° of roll and its screws lock the twist in. Three steps later the bottom coupler stops, from 0.75° on. Check the roll before the first screws.
3. **The far hanger counts half**, with hangers at 0.75 and 2.25 m. More than 3 mm too low, and the end at the joint stands so high (1.5 mm) that the top coupler stops.
4. **Let section B hang free.** Gripped stiffly, the sideways tolerance falls from 3.8 to 2.4 mm.
5. **A gap lengthwise cannot be felt.** Everything closes over 20 mm without a sign in the forces. It has to be looked at.
6. **Press with a tool that reaches round the housing.** The same press from inside alone swings the hung sections 14 mm aside; with the tool it is 1 mm.

## Wrong on purpose, and strength

| | |
| --- | --- |
| Far hanger 6 mm too low | the top coupler stops 93 mm before its place |
| Bottom coupler on first | no connector half gets in from below any more |
| A half left standing off 1 mm / 3 mm | the bottom coupler closes / stops 107 mm before its place |
| A half put into the other side | does not go in, pressed with 2,500 N |
| Screws not tightened | the joint opens by 1 mm at a pull of 390 N |
| Screws at 6.8 N m | it opens by 0.12 mm at 3,000 N |
| One hanger beside the joint missing, 3 m span (the most the manual allows) | opens 0.03 mm, sinks 0.3 mm |
| Both missing, 4.5 m span | opens 0.15 mm, carrying 178 N m |
| At rest | tilt 0.002°, no part moves by more than 0.002 mm in half a second |

## Sizes and where they come from

| | | |
| --- | --- | --- |
| Housing over its rails | 110.74 x 128.27 mm | [M] PDF p. 9 (printed 15) |
| Section, 400 A, 4 poles | 3 m, 21.3 kg | [G] PDF p. 70 (printed 4.23) |
| Set screws | 12 in each coupler, 24 in a joint | [G] PDF p. 132 (4.85), [M] PDF p. 12 (20) |
| Torque on them | 60 in-lb = 6.8 N m | [U] PDF p. 9 (14), step 9 |
| Copper starts inside the end | at least 25.4 mm | [M] PDF p. 13 (22) |
| Hanger rod, largest spacing | M12, 3 m | [G] PDF p. 129 (4.82), [M] PDF p. 12 (21) |
| Lever tool | 1.4 kg, turns 90° | [G] PDF p. 132 (4.85) |
| Order of the steps | | [M] PDF p. 9, steps 3 to 6, and p. 12 (20) |

[M] [Starline 400T5 Global manual V8](https://starlinepower.com/sites/default/files/files/DPC_BUS_Starline_Busway400T5G_Manual_V8.pdf) ·
[G] [Starline T3-T5 selection guide, metric](https://starlinepower.com/sites/default/files/2025-03/BUS_T3-T5-Track-Busway-PSG_Metric_T3-Joint-Kit_Corrections_R2%20(1).pdf) ·
[U] [Starline 400T5 US manual V8](https://starlinepower.com/sites/default/files/files/DPC_BUS_Starline_Busway_400T5_US_Manual_V8_0.pdf).
Only numbers were taken; no drawing was copied and this is not a maker's product.

## Estimated, because nobody publishes it

- **Forces:** 150 N from each spring leaf, friction 0.30 on copper and aluminium, 0.40 at the screws. The press force follows the leaf force in proportion. That it stays under 1,000 N is our choice, not a known limit.
- **Fit:** 0.5 mm of play and 2 mm of rounding on the couplers, 200 mm coupler length (the smaller T3 coupler is published with 152 mm), and the whole inner profile: rails, channels 11.6 mm high at the mouth, blades of 200 x 20 x 3.2 mm, plate, slot.
- **Screws:** 1/4 inch, because the US manual asks for a 1/8 inch hex key; 5.4 kN of clamp force at 6.8 N m.
- **Hangers:** springs that stand for 500 mm of free rod, about 10 N/mm sideways and 500 N/mm up and down.
- **Our reading of the manual:** the block between the couplers is drawn there but not explained; we let it hold the two halves apart. The halves are "keyed"; ours by the height of the blades. The lever tool is a plain shape of our own.

All of these stand at the top of `busway_joint.py`. Put in what you measure on your busway and run the test again: the tables change with it.

## Not tested

- No real part was measured, and no other simulator was tried: MuJoCo 4.2 only.
- With half the time step the press force changes by 9 %. Read the forces with that in mind.
- The sections do not bend. The version with a ground bar, elbows, feeds, plug-in units and anything electrical are left out.
- The hands in the test are points that push with a limited force and do not wiggle. A gripper is not in it.

## For your own scene

Bodies: `A`, `B` (sections), `top`, `bottom` (couplers), `ab`, `cn` (connector halves), `tool` with the joint `lever`. The sensors `*_off` give each part's distance from its place, in metres.
Loose parts are held in the air by the welds `hold_ab`, `hold_cn` and `hold_tool`: switch them off (`data.eq_active`) when your robot takes the part. `grip_B` holds section B stiffly; a weld per hanger can be switched off as well.
A screw is turned in by its control in mm: it meets the rail at about 1 mm, and every further 0.1 mm adds 1 kN. `hands.py` has a torque wrench for it, and hands for all steps.

CC0: use it as you like, no credit needed.
