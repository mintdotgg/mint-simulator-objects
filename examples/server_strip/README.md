# A 2U server that comes apart in five stages

![Left: the server with its air shroud, retaining bar, riser board and fan lifted out. Right: the force that takes each part out with its release and the force it withstands without; and the riser's force by grip position](server_strip.png)

Air shroud, retaining bar, riser board, fan and fan cage come out one after another, each along its own guides and with its own release.
Nothing is scripted: every hold is a shape, a spring or friction, so a half-pressed latch, a wrong order or a crooked pull fails the way a part fails.

```bash
pip install mujoco numpy
python -m mujoco.viewer --mjcf=server_strip.xml            # six fans, everything latched
python -m mujoco.viewer --mjcf=server_strip_released.xml   # levers up, bar loose, one fan
python test_server_strip.py                                # 68 checks, one to two minutes on 3 cores
python test_server_strip.py sweep                          # 100 more insertions, other clearances, other friction
python server_strip.py riser_pull_N=22 riser_guide=0.8     # writes the same server with other values
```

`server_strip.moved(model, data)` returns how far each part is from its seat, in mm and degrees: for a reward, or to catch a part that moves before its turn.

## The five stages

Simulated in MuJoCo 4.2, worst of five seeds, weight included. The page is that of the [owner's manual](https://newserverlife.com/upload/iblock/31a/Dell_PowerEdge_R740xd_Owners-manual.pdf).

| | Release | Comes out at | Without the release it stays at |
| --- | --- | --- | --- |
| 1 Air shroud | none, straight up out of four slots (p. 74) | 5.7 N | 40 N sideways |
| 2 Retaining bar | knob a quarter turn, front latch pinched with 10 N | 4.6 N | 80 N |
| 3 Riser board | none, a connector holds it (p. 138) | 31 N | 20 N |
| 4 Fan | tab pinched with 10 N (p. 78) | 15 N | 60 N |
| 5 Fan cage | both levers up, 4 N at the tip (p. 76) | 15 N | 150 N |

| Also tested | Result |
| --- | --- |
| Tilted by 20 degrees in five directions, with everything in and part by part | nothing leaves its seat; the cage slides up to 2.0 mm, the others up to 1.0 mm, all inside their clearance |
| Put back by a hand that is 1 mm off and turned by 1 degree about any axis | 25 of 25 seat, and 100 of 100 in the sweep. The bar's front end needs a push until it clicks |
| Riser pulled with 60 N while shroud and bar are in, or only the bar | rises 1.2 mm |
| Cage pulled with 150 N, levers closed, or only 25 degrees up | rises 0.8 mm, 0.5 mm |
| Fan or bar latch pinched with 5 N only; bar with one of its two latches forgotten | still held; the loose end of the bar lifts by about 10 mm |
| Fan pulled with 60 N first and pinched after | stays locked: friction on the hook is stronger than the finger |
| Fan lifted without its latch while the levers are up | the whole cage comes along |
| Fan lifted while the shroud is in | pushes the shroud up |
| Fan stopped 4 mm short, or bar not clicked in | not latched, 30 N and 40 N take them out |
| Riser pulled at one point of its top edge, free to turn, one run per point | 34 N above the connector, 24 N at the front end, 12 N at the rear end |
| Riser pushed sideways with 10 N at its top edge | tilts by 1.1 degrees |
| Hand 4.4 mm off to one side | riser 34.5 N, fan 16.5 N, cage 16.1 N |
| Two rubber fingers (friction 0.8) on the fan | 15 N of squeeze opens the latch and lifts the fan in one motion, 6 N does neither |
| The same fingers on the riser | 25 N pulls it out, at 12 N they slip |
| All five in order, laid on a table, no other part moved by more than 2 mm | 5 of 5 in every run, latched or from the released state |

## Clearances

Per side, measured in the seated file by the test. All are estimated. Where a name is given, it is a parameter.

| Pair | mm | Direction | Parameter |
| --- | --- | --- | --- |
| Shroud tab in its slot | 0.6 | X | `shroud_slot` |
| Shroud skirt to the slot ribs | 0.8 | Y | `shroud_side` |
| Shroud tab to the side wall | 1.0 | Y | |
| Shroud lip over the fan | 1.0 | Z | |
| Shroud plate over the riser's front ear, and over the bar | 4.0 | Z | |
| Bar tongue in the front fork | 0.6 | Y | `bar_fork` |
| Bar rear plate in its two slots | 0.6 | X | `bar_slot` |
| Bar fingers over the riser's top edge | 1.0 | Z | |
| Riser board in its two guides | 0.5 | Y | `riser_guide` |
| Riser board to its end stops, plug to the ends of its socket | 1.2, 0.8 | X | |
| Fan to the walls of its bay | 0.5 | Y | `fan_side` |
| Fan to the front and rear of its bay | 0.6 | X | `fan_depth` |
| Fan plug to the ends of its socket | 0.8 | Y | |
| Cage groove on its rail | 0.6 | X | `cage_rail` |
| Cage ends to the side walls, groove floor to the rail | 2.0 | Y | `cage_side` |
| All five hooks and tongues before they hold | 0.5 | Z | `latch_gap` |
| Riser plug between its sprung contacts | -0.35 | Y | `RISER_BITE` |
| Fan plug between its sprung contacts | -0.30 | X | `FAN_BITE` |

The hooks reach 2.5 mm (bar), 2.2 mm (fan) and 9 mm (knob) under their ledges; a lever hook follows an arc round its own axis, so a pull on the cage cannot turn it.
With all clearances halved, or half as large again, 49 of 50 insertions still seat.

## What to tune

All in one table at the top of `server_strip.py`: sizes with their source, then `P0`.

| | Values | What it changes |
| --- | --- | --- |
| `riser_pull_N`, `fan_plug_N` | 30, 12 N | the pull that frees each plug. Asked for 15 to 55 N, the riser gives it within 9 %; the fan adds 1 to 2 N of guide friction |
| `fan_press_N`, `bar_press_N`, `lever_N`, `knob_Nm` | 8, 8, 4 N, 0.1 N m | the finger forces |
| `mu`, `mu_plug`, `mu_latch` | 0.25, 0.30, 0.15 | guides, contacts, latch faces. With the hand 4.4 mm off, `mu` from 0.10 to 0.40 moves the riser only from 33 to 36 N |
| `shroud_kg`, `bar_kg`, `riser_kg`, `fan_kg`, `cage_kg` | 0.45, 0.35, 0.18, 0.13, 0.60 | masses |

## Solver settings

Time steps of 0.5, 1, 2 and 4 ms give 30.7 to 31.5 N for the riser; the fan rises from 15 to 17 N at 2 ms and 20 N at 4 ms. Every part comes out and every latch holds at all four.
32, 64 and 128 solver iterations give the same forces. At 2 ms one server ran 6 to 14 times faster than real time on one core of a shared machine.

The contact settings matter more than friction. With MuJoCo's defaults (solref 0.02, solimp 0.9 0.95, pyramidal cone) the same riser lets go at 2 N when it is lifted at 5 mm/s
and at 7 N at 80 mm/s, instead of 28 and 33 N: a soft contact swallows the 0.35 mm by which its contacts are sprung. Check this first if you import the file elsewhere.

`test_warp.py` runs six servers in one MuJoCo Warp 4.2 batch: riser 31.5 N (31.8 in MuJoCo), fan 14.9 N (14.9), cage with its fan 26.5 N (26.5), and the three holds agree to 0.01 mm. That was on a CPU; no GPU was used.

## Where the sizes come from

| Size | Source |
| --- | --- |
| Body 434.0 x 86.8 mm, 482.0 over the ears, 678.8 from the ears to the rear wall, 22.0 in front of them | [Owner's manual](https://newserverlife.com/upload/iblock/31a/Dell_PowerEdge_R740xd_Owners-manual.pdf), table 15, p. 26 |
| Order and releases | the same, p. 74 to 79 and 135 to 138 |
| Plan of the parts: shroud 234 x 430 mm, bar 238 x 323, riser 261 long, fan 47 deep, cage 71 deep; where they stand | outlines in a published picture from above, with a 10 cm scale bar |
| Pitch of the fan bays 62.4 mm, middle bracket, levers | scaled from the photograph on p. 72 of the manual |
| Riser connector 85 mm from the front end, 17.5 mm wide, beside the board | scaled from the photograph in [a dealer's listing](https://www.servershop24.de/en/dell-r740-r740xd-riser-card/a-123057/) |
| Riser 0.18 kg, bare cage 0.60 kg, shroud 0.45 kg | dealer's listings: [riser](https://www.servershop24.de/en/dell-r740-r740xd-riser-card/a-123057/), [cage](https://www.servershop24.de/en/dell-r740-r740xd-fan-cage/a-131462/), [shroud](https://www.servershop24.de/en/dell-r740xd-air-baffle/a-133934/) |
| Fan 0.13 kg | a dealer's listing seen in a search result; the page itself did not open |

**Estimated:** every clearance, force, friction value and latch shape; all heights inside the chassis; wall and sheet thickness; the mass of the bar; the shroud's lip over the fans.
For scale: a x16 PCI Express card edge must hold at least 12 N and may take up to 94 N to push in (CEM specification 3.0, table 6-6, p. 103, times 82 contact pairs). The riser's connector is of another type.

**Not like a real server:** the bar's two latches are our choice. The real riser sits on standoffs, here it runs in two slotted guides. Only one fan has a plug; the other five are fixed in the cage. No cables, no lid, no flexing plastic.
The shroud has no snap: a hard pull on a part below it pushes it up instead of being stopped.

**Not tested:** no real server was measured. Not run in Isaac Sim or PhysX, on a GPU, or with a complete robot; the gripper test uses two plain pads. Tilting turns gravity, the server itself stands still.
A cage lever between about 30 and 70 degrees slips off its stud under load.

CC0. No brand marks on the object; the sizes are those of a common 2U server.
