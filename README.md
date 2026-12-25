# Simulator objects for Isaac Sim, Isaac Lab and MuJoCo

33 SimReady objects for robot simulation: doors, drawers, appliances, tools, wiring parts and warehouse gear a robot can open, press, turn and
carry. Each one has the size of a real one, with masses, friction, collision shapes and, where the real one
moves, working joints, and comes as **MJCF, URDF,
OpenUSD and GLB**. The MJCF and USD files pass their tests in MuJoCo and Isaac Sim (5.1 and 6.3), the URDF files theirs in PyBullet and Drake (all but the wire), and the
measured values are in this repository.
All 33 USD files also pass NVIDIA's SimReady validator, profile `Robotics-Prop` 5.0.0. On [Hugging Face](https://huggingface.co/datasets/mintgg/simready-assets), 32 of them also carry their results in NVIDIA's
runtime benchmark in Isaac Sim 6.2: 753 of 768 tests pass, and [the other 15 are listed](https://huggingface.co/datasets/mintgg/simready-assets/blob/main/nvidia_benchmark.md).
In Isaac Lab, [one script](examples/isaac_lab_doors.py) runs 1,024 of the doors at once.

Free for anything, including commercial work ([CC0](LICENSE)). No credit needed. One exception: the shapes in [examples/ycb_hollow](examples/ycb_hollow) follow the YCB scans and are CC BY 4.0.

**[Pull the doors and drawers in your browser](https://mintdotgg.github.io/mint-simulator-objects/).** It is real MuJoCo physics on these very files, with nothing to install.

[![A cursor pulls a closed door with 60 newtons and it stays shut. Then it presses the lever down and the door swings open. A drawer, a toaster and an emergency stop follow](examples/live.webp)](https://mintdotgg.github.io/mint-simulator-objects/)

[On Hugging Face](https://huggingface.co/datasets/mintgg/simready-assets) · [Download everything as one ZIP](https://github.com/mintdotgg/mint-simulator-objects/archive/refs/heads/main.zip) · [Pictures and what each one does](https://mint.gg/made-to-order?ref=github-simulator-objects) ·
[Acceptance checklist](ACCEPTANCE.md) · [How to get your products into NVIDIA's SimReady Central](SIMREADY-CENTRAL.md) · [Need another object?](#need-an-object-that-is-not-here)

<table>
<tr>
<td width="50%"><img src="examples/franka_plug.webp" width="100%" alt="A robot arm pushes a grounded plug into a wall outlet and lets go"></td>
<td width="50%"><img src="examples/franka_cells.webp" width="100%" alt="A robot arm picks up two loose battery cells and puts them into the empty pockets of a tray"></td>
</tr>
<tr>
<td width="50%"><img src="examples/wiring_parts.webp" width="100%" alt="A screwdriver backs a terminal screw out, pliers bend a brass tab, and a copper wire is bent round a post"></td>
<td width="50%">A driver bit backs a terminal screw out by five turns, pliers bend the side tab, and the wire goes round a post and stays bent. The script is <a href="examples/wiring_demo.py"><code>examples/wiring_demo.py</code></a>.</td>
</tr>
<tr>
<td width="50%"><img src="examples/isaac_doors.webp" width="100%" alt="256 navy doors in white frames: their levers turn one after another and the doors swing open in a wave"></td>
<td width="50%">256 entry doors in Isaac Lab. Each one is pulled from the start and stays shut until its own lever turns. Every door and lever moves as simulated. The picture was rendered afterwards, with the doors closer together. <a href="examples/isaac_lab_doors.py"><code>examples/isaac_lab_doors.py</code></a> runs 1,024 at once.</td>
</tr>
<tr>
<td width="50%"><a href="examples/camshaft_loading"><img src="examples/camshaft_loading/camshaft_loading.webp" width="100%" alt="A robot arm lifts a camshaft out of a tray of eight, turns to a conveyor and sets it down in a fixture"></a></td>
<td width="50%">A job from an engine plant, in three parts made for it: a <a href="examples/camshaft_loading">camshaft, its tray and the fixture on the conveyor</a>, tested in MuJoCo and Drake. Up to 1 mm too far along, the shaft drops in. At 2.5 mm it wedges.</td>
</tr>
<tr>
<td width="50%"><a href="examples/bowl_and_mug"><img src="examples/bowl_and_mug/bowl_and_mug.jpg" width="100%" alt="Left: a cream bowl and a blue mug. Right: the same two, shown as the coloured collision shapes they are made of"></a></td>
<td width="50%">A <a href="examples/bowl_and_mug">bowl and a mug that are really hollow</a>, made of 218 and 43 simple shapes that are at most 0.51 mm off the true surface. The script that tiles them works for other round bowls, cups and pots too.</td>
</tr>
<tr>
<td width="50%"><a href="examples/osfp_transceiver"><img src="examples/osfp_transceiver/osfp.png" width="100%" alt="A transceiver half way into its cage, and the force it takes to push it in and pull it out"></a></td>
<td width="50%">An <a href="examples/osfp_transceiver">OSFP transceiver that clicks into its cage</a>, with spring flaps, pockets and a pull tab. It takes 31 N to push in and 16 N to take out, both within the specification, and it holds at 200 N.</td>
</tr>
<tr>
<td width="50%"><a href="examples/drawer_fit"><img src="examples/drawer_fit/drawer_fit.png" width="100%" alt="A lab drawer, and its pull force before and after fitting"></a></td>
<td width="50%">A <a href="examples/drawer_fit">lab drawer that takes its values from a measured one</a>: a script reads a few recorded pulls and sets mass, friction and damping. Tested on 30 simulated drawers.</td>
</tr>
<tr>
<td width="50%"><a href="examples/deck_hatch"><img src="examples/deck_hatch/deck_hatch.png" width="100%" alt="A deck hatch with a red handwheel, closed and open"></a></td>
<td width="50%">A <a href="examples/deck_hatch">deck hatch</a> with a handwheel, three dogs and a counterbalanced lid. Locked, it holds 600 N.</td>
</tr>
</table>

A Franka Panda from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) plugs in the plug and loads two cells into
the tray. The plug starts between its fingers. The poses are scripted; the contacts are ordinary MuJoCo contacts, and nothing is attached
or moved by hand. The script is [`examples/franka_demo.py`](examples/franka_demo.py).

|  |  |  |  |
|:-:|:-:|:-:|:-:|
| <a href="objects/tool_cabinet_5drawer"><img src="images/tool_cabinet_5drawer.webp" width="200" alt="Rolling tool cabinet, 5 drawers"></a><br>[Rolling tool cabinet](objects/tool_cabinet_5drawer) | <a href="objects/door_lever_36x80"><img src="images/door_lever_36x80.webp" width="200" alt="Entry door with working lever latch"></a><br>[Entry door with working lever latch](objects/door_lever_36x80) | <a href="objects/microwave_countertop"><img src="images/microwave_countertop.webp" width="200" alt="Countertop microwave"></a><br>[Countertop microwave](objects/microwave_countertop) | <a href="objects/control_panel_estop"><img src="images/control_panel_estop.webp" width="200" alt="Industrial control panel with E-stop"></a><br>[Industrial control panel with E-stop](objects/control_panel_estop) |
| <a href="objects/parcel_box_12x9x6"><img src="images/parcel_box_12x9x6.webp" width="200" alt="Shipping box with four folding flaps"></a><br>[Shipping box with four folding flaps](objects/parcel_box_12x9x6) | <a href="objects/kitchen_base_cabinet"><img src="images/kitchen_base_cabinet.webp" width="200" alt="Kitchen base cabinet, 30 in, 2 doors and a drawer"></a><br>[Kitchen base cabinet](objects/kitchen_base_cabinet) | <a href="objects/refrigerator_top_freezer"><img src="images/refrigerator_top_freezer.webp" width="200" alt="Top-freezer refrigerator, 28 in"></a><br>[Top-freezer refrigerator](objects/refrigerator_top_freezer) | <a href="objects/dishwasher_24in"><img src="images/dishwasher_24in.webp" width="200" alt="Built-in dishwasher, 24 in"></a><br>[Built-in dishwasher](objects/dishwasher_24in) |
| <a href="objects/washer_front_load"><img src="images/washer_front_load.webp" width="200" alt="Front-loading washing machine"></a><br>[Front-loading washing machine](objects/washer_front_load) | <a href="objects/toaster_2slice"><img src="images/toaster_2slice.webp" width="200" alt="2-slice toaster"></a><br>[2-slice toaster](objects/toaster_2slice) | <a href="objects/pedal_bin_30l"><img src="images/pedal_bin_30l.webp" width="200" alt="Pedal bin, 30 litres"></a><br>[Pedal bin](objects/pedal_bin_30l) | <a href="objects/tote_attached_lid"><img src="images/tote_attached_lid.webp" width="200" alt="Warehouse tote with two attached lids"></a><br>[Warehouse tote with two attached lids](objects/tote_attached_lid) |
| <a href="objects/kitchen_tap"><img src="images/kitchen_tap.webp" width="200" alt="Kitchen tap with a swivel spout and one lever"></a><br>[Kitchen tap with a swivel spout and one lever](objects/kitchen_tap) | <a href="objects/valve_station"><img src="images/valve_station.webp" width="200" alt="Pipe with a ball valve and a gate valve"></a><br>[Pipe with a ball valve and a gate valve](objects/valve_station) | <a href="objects/toolbox_19in"><img src="images/toolbox_19in.webp" width="200" alt="Steel toolbox with two latches"></a><br>[Steel toolbox with two latches](objects/toolbox_19in) | <a href="objects/oven_range_30in"><img src="images/oven_range_30in.webp" width="200" alt="Electric range with oven, 30 in"></a><br>[Electric range with oven](objects/oven_range_30in) |
| <a href="objects/laptop_14in"><img src="images/laptop_14in.webp" width="200" alt="14-inch laptop"></a><br>[14-inch laptop](objects/laptop_14in) | <a href="objects/office_chair"><img src="images/office_chair.webp" width="200" alt="Office chair on five casters"></a><br>[Office chair on five casters](objects/office_chair) | <a href="objects/breaker_panel"><img src="images/breaker_panel.webp" width="200" alt="Electrical panel with 12 breakers"></a><br>[Electrical panel with 12 breakers](objects/breaker_panel) | <a href="objects/exit_door_push_bar"><img src="images/exit_door_push_bar.webp" width="200" alt="Steel exit door with a push bar"></a><br>[Steel exit door with a push bar](objects/exit_door_push_bar) |
| <a href="objects/bench_vise"><img src="images/bench_vise.webp" width="200" alt="Bench vise, 4 in jaws"></a><br>[Bench vise](objects/bench_vise) | <a href="objects/wheelie_bin_120l"><img src="images/wheelie_bin_120l.webp" width="200" alt="Wheeled bin, 120 litres"></a><br>[Wheeled bin](objects/wheelie_bin_120l) | <a href="objects/electric_kettle"><img src="images/electric_kettle.webp" width="200" alt="Electric kettle, 1.7 litres"></a><br>[Electric kettle](objects/electric_kettle) | <a href="objects/parts_rack_9bin"><img src="images/parts_rack_9bin.webp" width="200" alt="Parts rack with nine pull-out bins"></a><br>[Parts rack with nine pull-out bins](objects/parts_rack_9bin) |
| <a href="objects/sliding_window"><img src="images/sliding_window.webp" width="200" alt="Sliding window with a latch"></a><br>[Sliding window with a latch](objects/sliding_window) | <a href="objects/outlet_duplex_5_15"><img src="images/outlet_duplex_5_15.webp" width="200" alt="Duplex wall outlet with sprung contacts"></a><br>[Duplex wall outlet with sprung contacts](objects/outlet_duplex_5_15) | <a href="objects/plug_nema_5_15"><img src="images/plug_nema_5_15.webp" width="200" alt="Grounded plug for the wall outlet"></a><br>[Grounded plug for the wall outlet](objects/plug_nema_5_15) | <a href="objects/receptacle_5_15_loose"><img src="images/receptacle_5_15_loose.webp" width="200" alt="Loose duplex receptacle with driven screws and break-off tabs"></a><br>[Loose duplex receptacle with driven screws and break-off tabs](objects/receptacle_5_15_loose) |
| <a href="objects/driver_bit_cross"><img src="images/driver_bit_cross.webp" width="200" alt="Quarter-inch driver bit that fits the terminal screws"></a><br>[Quarter-inch driver bit that fits the terminal screws](objects/driver_bit_cross) | <a href="objects/wire_12awg_300mm"><img src="images/wire_12awg_300mm.webp" width="200" alt="Solid copper wire, 12 AWG, 300 mm, that bends and stays bent"></a><br>[Solid copper wire](objects/wire_12awg_300mm) | <a href="objects/battery_cell_4680"><img src="images/battery_cell_4680.webp" width="200" alt="Cylindrical battery cell, 46 x 80 mm"></a><br>[Cylindrical battery cell](objects/battery_cell_4680) | <a href="objects/cell_tray_20"><img src="images/cell_tray_20.webp" width="200" alt="Tray for 20 cylindrical cells"></a><br>[Tray for 20 cylindrical cells](objects/cell_tray_20) |
| <a href="objects/window_double_hung_36x60"><img src="images/window_double_hung_36x60.webp" width="200" alt="Double-hung window, 36 x 60 in"></a><br>[Double-hung window](objects/window_double_hung_36x60) |  |  |  |

## Use them

**MuJoCo**, one object on its own:

```bash
python -m mujoco.viewer --mjcf=objects/door_lever_36x80/door_lever_36x80.xml
```

The door is fixed in place. Loose objects need a floor, as in this scene. Its three options are the ones the objects were tested with, at
a time step of 2 ms (1 ms for the driver bit):

```python
import mujoco

scene = mujoco.MjSpec()
scene.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
scene.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
scene.option.impratio = 10
scene.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[5, 5, 0.1])
for name, x in (("tool_cabinet_5drawer", 0), ("washer_front_load", 1.2)):
    part = mujoco.MjSpec.from_file(f"objects/{name}/{name}.xml")
    scene.attach(part, prefix=f"{name}/", frame=scene.worldbody.add_frame(pos=[x, 0, 0]))
model = scene.compile()
```

**Isaac Sim**: add a ground plane, then drag a `.usda` file into the stage, or

```python
from isaacsim.core.utils.stage import add_reference_to_stage

add_reference_to_stage("/path/to/objects/door_lever_36x80/door_lever_36x80.usda", "/World/Door")
```

In Isaac Sim 6, the older `World` and `SingleArticulation` classes start each sprung joint at its spring's target when you call `world.reset()`. For a
preloaded spring that lies beyond the stop, so levers snap back once and the office chair hops about 30 mm. Three lines after the reset prevent it:

```python
import numpy as np
from isaacsim.core.utils.types import ArticulationAction

targets = obj.get_applied_action().joint_positions
obj.set_joint_positions(np.zeros(obj.num_dof))
obj.apply_action(ArticulationAction(joint_positions=targets))  # set_joint_positions() moved the springs' targets too
```

Dragging a file into the stage and pressing Play needs nothing.

**Isaac Lab 3.1**: [`examples/isaac_lab_doors.py`](examples/isaac_lab_doors.py) loads 1,024 doors at once. Pulled with 60 N, all 1,024 stay shut. With the
lever turned, all 1,024 open. It simulates 8 seconds in 7 on one NVIDIA L4, and Isaac Sim does not have to be installed.

```python
door = ArticulationCfg(
    prim_path="{ENV_REGEX_NS}/Door",
    spawn=sim_utils.UsdFileCfg(usd_path="/path/to/objects/door_lever_36x80/door_lever_36x80.usda"),
    actuators={},  # keeps the springs, friction and limits in the file
)
```

- All 33 objects load there with all 205 joints and come to rest (PhysX backend, 16 copies each). Load the four without joints as `RigidObjectCfg`.
- Start loose objects 5 mm above the floor, with `init_state=ArticulationCfg.InitialStateCfg(pos=(0, 0, 0.005))`. Placed exactly on it, this backend
  threw some copies of the microwave and the toolbox.
- With the Newton backend the simulation fails when the lever turns, so we do not support it yet.

**PyBullet and Drake**: load the `.urdf`, and the 12 fixed objects with a fixed base.

```python
import pybullet as p

p.connect(p.GUI)
door = p.loadURDF("objects/door_lever_36x80/door_lever_36x80.urdf", useFixedBase=True, flags=p.URDF_USE_INERTIA_FROM_FILE)
```

**Genesis** (genesis-world 1.7.0): 32 of the 33 MJCF files load. Genesis reads how stiff a spring is but not where it rests, so sprung parts sag until you
add one steady force; [`examples/genesis_springs.py`](examples/genesis_springs.py) shows how. Then 27 objects rest and move as they do in MuJoCo
([`tests_genesis.json`](tests_genesis.json)). Levers and pedals that drive another part do not work there, because Genesis does not read tendons.

In Drake, use a discrete `MultibodyPlant` with the SAP contact solver: parts that follow another part (`<mimic>`) need it. For **ROS**, see the mesh
paths under [Good to know](#good-to-know).

## The objects

| Folder | Object | Size, mm | Mass, kg | Joints | What to know |
|---|---|---|---|---|---|
| [`tool_cabinet_5drawer`](objects/tool_cabinet_5drawer)<br>[try it](https://mintdotgg.github.io/mint-simulator-objects/#tool_cabinet_5drawer) | Rolling tool cabinet, 5 drawers | 745 × 482 × 863 | 46.96 | 11 | Drawers have real cavities: put things in them and they carry the load. Two rigid and two swivel casters, each wheel rolls. Push it by the side handle and it steers. |
| [`door_lever_36x80`](objects/door_lever_36x80)<br>[try it](https://mintdotgg.github.io/mint-simulator-objects/#door_lever_36x80) | Entry door with working lever latch | 1,040 × 193 × 2,105 | 54.86 | 3 | The door cannot open until a lever turns about 35 degrees: the bolt sits in a real pocket in the jamb. Pushed shut, the bevelled bolt rides over the strike plate and clicks in (MJCF). URDF and USD tie the bolt to the lever. |
| [`microwave_countertop`](objects/microwave_countertop)<br>[try it](https://mintdotgg.github.io/mint-simulator-objects/#microwave_countertop) | Countertop microwave | 484 × 408 × 281 | 12.51 | 5 | The heavy side is on the right, behind the controls, as in a real one, so its balance point is 52 mm right of the middle. The door stays where you leave it. The turntable carries a plate and spins. |
| [`control_panel_estop`](objects/control_panel_estop)<br>[try it](https://mintdotgg.github.io/mint-simulator-objects/#control_panel_estop) | Industrial control panel with E-stop | 308 × 247 × 429 | 9.66 | 6 | The door opens only after the quarter-turn latch swings its tongue clear of the frame lip. E-stop needs about 10 N to start moving and 21 N to bottom out, then springs back. It does not lock down. |
| [`parcel_box_12x9x6`](objects/parcel_box_12x9x6)<br>[try it](https://mintdotgg.github.io/mint-simulator-objects/#parcel_box_12x9x6) | Shipping box with four folding flaps | 309 × 233 × 152 | 0.23 | 4 | Flaps spring to about 90 degrees like fresh cardboard and can fold flat against the outside. Closed, the short flaps tuck under the long ones. It holds a load inside. |
| [`kitchen_base_cabinet`](objects/kitchen_base_cabinet)<br>[try it](https://mintdotgg.github.io/mint-simulator-objects/#kitchen_base_cabinet) | Kitchen base cabinet, 30 in, 2 doors and a drawer | 774 × 641 × 914 | 80.60 | 3 | The drawer opens with 10 kg inside, and the shelf holds 20 kg. Door hinges have friction, so the doors stay where you leave them. |
| [`refrigerator_top_freezer`](objects/refrigerator_top_freezer)<br>[try it](https://mintdotgg.github.io/mint-simulator-objects/#refrigerator_top_freezer) | Top-freezer refrigerator, 28 in | 711 × 770 × 1,676 | 73.80 | 3 | Both cabinets are hollow, with glass shelves, door bins and a crisper drawer that carry things. The magnetic pull of the door seals is not modelled, so the doors open with far less force than on a real one. |
| [`dishwasher_24in`](objects/dishwasher_24in)<br>[try it](https://mintdotgg.github.io/mint-simulator-objects/#dishwasher_24in) | Built-in dishwasher, 24 in | 598 × 665 × 815 | 30.80 | 3 | The racks come out only while the door is down, as in a real one. A spring balances the door, so it stays open or half open. |
| [`washer_front_load`](objects/washer_front_load)<br>[try it](https://mintdotgg.github.io/mint-simulator-objects/#washer_front_load) | Front-loading washing machine | 598 × 660 × 848 | 68.21 | 5 | The drum is hollow, turns freely and has three lifters, so clothes and blocks tumble in it. The counterweight sits low, as in a real one. |
| [`toaster_2slice`](objects/toaster_2slice)<br>[try it](https://mintdotgg.github.io/mint-simulator-objects/#toaster_2slice) | 2-slice toaster | 322 × 170 × 186 | 1.53 | 4 | Both slots are real: drop bread in and the lever carries it down and back up. The lever springs back when you let go. It does not lock down as a real one does while it is on. |
| [`pedal_bin_30l`](objects/pedal_bin_30l)<br>[try it](https://mintdotgg.github.io/mint-simulator-objects/#pedal_bin_30l) | Pedal bin, 30 litres | 302 × 375 × 647 | 3.48 | 2 | Press the pedal and the lid opens, let go and it falls shut. In MuJoCo the lid also lifts by hand. The bin is hollow: things dropped in stay in. |
| [`tote_attached_lid`](objects/tote_attached_lid)<br>[try it](https://mintdotgg.github.io/mint-simulator-objects/#tote_attached_lid) | Warehouse tote with two attached lids | 648 × 418 × 319 | 3.34 | 2 | 600 x 400 mm footprint. The lids fold right back and hang down the sides. It carries 25 kg by its grips. |
| [`kitchen_tap`](objects/kitchen_tap)<br>[try it](https://mintdotgg.github.io/mint-simulator-objects/#kitchen_tap) | Kitchen tap with a swivel spout and one lever | 102 × 236 × 404 | 1.62 | 3 | Tilt the lever outwards for flow, turn it forwards or back for temperature, swing the spout from side to side. Its origin is on the worktop. Water is not modelled. |
| [`valve_station`](objects/valve_station)<br>[try it](https://mintdotgg.github.io/mint-simulator-objects/#valve_station) | Pipe with a ball valve and a gate valve | 620 × 121 × 142 | 4.37 | 3 | The blue lever is a quarter turn from open to closed. The red wheel takes four turns, and its stem rises as it opens. Its origin is on the wall. Flow is not modelled. |
| [`toolbox_19in`](objects/toolbox_19in)<br>[try it](https://mintdotgg.github.io/mint-simulator-objects/#toolbox_19in) | Steel toolbox with two latches | 480 × 248 × 241 | 3.13 | 4 | The latches hook under real catches, so the lid stays shut until both are open. It can be carried by its folding handle with tools inside. |
| [`oven_range_30in`](objects/oven_range_30in)<br>[try it](https://mintdotgg.github.io/mint-simulator-objects/#oven_range_30in) | Electric range with oven, 30 in | 760 × 725 × 914 | 81.72 | 7 | The rack slides out only while the oven door is down, and carries a load. Springs balance the door, so it stays open. |
| [`laptop_14in`](objects/laptop_14in)<br>[try it](https://mintdotgg.github.io/mint-simulator-objects/#laptop_14in) | 14-inch laptop | 312 × 221 × 23 | 1.40 | 1 | The hinge has friction, so the screen stays at any angle. A 4.1 N lift at the front edge opens it without lifting the base. |
| [`office_chair`](objects/office_chair)<br>[try it](https://mintdotgg.github.io/mint-simulator-objects/#office_chair) | Office chair on five casters | 627 × 574 × 1,148 | 13.95 | 12 | Every caster swivels and rolls, the seat turns and the backrest leans on a spring. The seat height is fixed. Cushions are rigid. |
| [`breaker_panel`](objects/breaker_panel)<br>[try it](https://mintdotgg.github.io/mint-simulator-objects/#breaker_panel) | Electrical panel with 12 breakers | 365 × 113 × 560 | 9.37 | 14 | Each breaker flips on its own and stays where it is put. The main breaker is stiffer. Its origin is on the wall. |
| [`exit_door_push_bar`](objects/exit_door_push_bar)<br>[try it](https://mintdotgg.github.io/mint-simulator-objects/#exit_door_push_bar) | Steel exit door with a push bar | 1,014 × 131 × 2,170 | 66.56 | 3 | Pressing the bar anywhere along it draws the bolt, and the door swings away from you. Pushed shut, the bevelled bolt clicks in again (MJCF). It has no door closer. |
| [`bench_vise`](objects/bench_vise)<br>[try it](https://mintdotgg.github.io/mint-simulator-objects/#bench_vise) | Bench vise, 4 in jaws | 188 × 237 × 165 | 15.68 | 2 | One turn of the handle moves the jaw 6 mm, and ten turns open it fully. Turning it back clamps: 2 N m gives 2,090 N. A real vise gives less, because thread friction is not modelled. Its origin is on the bench top. Mount it at the front edge, so the handle can swing below the top. |
| [`wheelie_bin_120l`](objects/wheelie_bin_120l)<br>[try it](https://mintdotgg.github.io/mint-simulator-objects/#wheelie_bin_120l) | Wheeled bin, 120 litres | 524 × 634 × 895 | 10.95 | 3 | It stands on its front foot and two wheels. With a foot on the axle, a pull on the handle tips it back. The bin is hollow and its lid folds right back. |
| [`electric_kettle`](objects/electric_kettle)<br>[try it](https://mintdotgg.github.io/mint-simulator-objects/#electric_kettle) | Electric kettle, 1.7 litres | 158 × 241 × 221 | 0.94 | 2 | The kettle is hollow and has a real handle to grasp and pour with. The lid stays open where you leave it. Water is not modelled, and it comes without its power base. |
| [`parts_rack_9bin`](objects/parts_rack_9bin)<br>[try it](https://mintdotgg.github.io/mint-simulator-objects/#parts_rack_9bin) | Parts rack with nine pull-out bins | 640 × 320 × 620 | 19.08 | 9 | Each bin is hollow and slides out on its own, with an open front to reach in. It stands firm with every top bin pulled out. |
| [`sliding_window`](objects/sliding_window)<br>[try it](https://mintdotgg.github.io/mint-simulator-objects/#sliding_window) | Sliding window with a latch | 1,000 × 100 × 900 | 25.49 | 2 | Turn the latch a quarter turn and the left sash slides. Its origin is on the wall, at its centre. |
| [`outlet_duplex_5_15`](objects/outlet_duplex_5_15) | Duplex wall outlet with sprung contacts | 220 × 65 × 220 | 0.91 | 11 | The slots are real openings, with about 0.4 mm of play on each side of a blade and 0.3 mm around the ground pin. Six sprung brass contacts grip the plug, so it takes force to push in and to pull out. The five terminal screws turn three full turns. They do not travel in and out. |
| [`plug_nema_5_15`](objects/plug_nema_5_15) | Grounded plug for the wall outlet | 25 × 115 × 27 | 0.05 | 0 | Blades 6.3 x 1.5 mm, 12.7 mm apart, round ground pin 11.9 mm below them. |
| [`receptacle_5_15_loose`](objects/receptacle_5_15_loose) | Loose duplex receptacle with driven screws and break-off tabs | 46 × 34 × 104 | 0.08 | 16 | Each terminal screw turns five times and backs out 0.79 mm per turn, as an 8-32 screw does. Its cross recess is a real opening, so a driver bit can turn it. In Isaac Sim the two side tabs break off at 0.15 N m. In MuJoCo they bend at 0.15 N m and stay bent. The mounting strap has two open screw holes, 83.3 mm apart. |
| [`driver_bit_cross`](objects/driver_bit_cross) | Quarter-inch driver bit that fits the terminal screws | 7 × 6 × 50 | 0.02 | 0 | The cross tip has 0.13 mm of play on each side in the screw's recess. The tip is at the origin and points down. |
| [`wire_12awg_300mm`](objects/wire_12awg_300mm) | Solid copper wire, 12 AWG, 300 mm, that bends and stays bent | 302 × 3 × 3 | 0.01 | 59 | Sixty 5 mm pieces joined by hinges that give at 0.14 N m, an estimate for soft 12 AWG copper, and stay where they are. Change one number per joint for another gauge. Both ends are stripped for 15 mm. It does not spring back, and the insulation cannot be cut or stripped. |
| [`battery_cell_4680`](objects/battery_cell_4680) | Cylindrical battery cell, 46 x 80 mm | 46 × 46 × 80 | 0.36 | 0 | 46 mm across, 80 mm tall, 355 g. |
| [`cell_tray_20`](objects/cell_tray_20) | Tray for 20 cylindrical cells | 324 × 214 × 48 | 0.62 | 0 | 20 square pockets, 48 mm wide: a 46 mm cell drops in with 1 mm to spare on each side. Handles on both ends, wide enough for a gripper or a gloved hand. |
| [`window_double_hung_36x60`](objects/window_double_hung_36x60)<br>[try it](https://mintdotgg.github.io/mint-simulator-objects/#window_double_hung_36x60) | Double-hung window, 36 x 60 in | 1,074 × 143 × 1,644 | 41.56 | 3 | Both sashes slide and stay where you leave them, as with a balance spring. The lower sash cannot lift until the lock is turned. |

## Files, per object

Copy an object's whole folder: the MJCF and URDF files read the `meshes`, `collision` and `textures` folders beside them.

| File | For |
|---|---|
| `<name>.usda` + `payload/` | Isaac Sim and other OpenUSD tools. Geometry and physics are separate layers |
| `<name>.xml` | MuJoCo |
| `<name>.urdf` | PyBullet, Drake, ROS and others |
| `<name>.glb` | Viewers and game engines, one node per moving part |
| `asset.json` | Size, masses, joints, friction and collision shapes as plain data |

Units are metres, kilograms and seconds. Z is up and the front faces -Y, except in the GLB files, which follow glTF: Y is up and
the front faces +Z. Floor objects have their origin on the floor.

- The two electrical panels, the sliding window and the pipe have their origin on the wall, at their centre. So does the wall outlet:
  its slot faces are at y = -6 mm.
- For the double-hung window, y = 0 is the wall surface on the room side and z = 0 is the bottom of the frame.
- The tap and the vise have their origin on the worktop.
- The plug's origin is on the front of its body, halfway between the two flat blades, and the blades point to +Y. To line it up with
  the outlet's upper socket, put it at x = 0, z = 22.55 mm.
- The loose receptacle's origin is at its centre and the plug's is on its face, so raise them 52 mm and 19 mm before you put them on
  a floor.
- The wire starts at its origin and runs along +X. Raise it 2 mm before you put it on a floor.
- To fill the cell tray, put cells at z = 8 mm in its frame, on a 52.5 mm grid.

## Tests

| Object | MuJoCo | Isaac Sim | NVIDIA asset validator |
|---|---|---|---|
| Rolling tool cabinet, 5 drawers | 28 of 28 | 13 of 13 | 0 failures, 6 warnings |
| Entry door with working lever latch | 20 of 20 | 11 of 11 | 0 failures, 2 warnings |
| Countertop microwave | 25 of 25 | 11 of 11 | 0 failures, 3 warnings |
| Industrial control panel with E-stop | 28 of 28 | 15 of 15 | 0 failures, 3 warnings |
| Shipping box with four folding flaps | 18 of 18 | 7 of 7 | 0 failures, 3 warnings |
| Kitchen base cabinet, 30 in, 2 doors and a drawer | 20 of 20 | 9 of 9 | 0 failures, 2 warnings |
| Top-freezer refrigerator, 28 in | 22 of 22 | 9 of 9 | 0 failures, 2 warnings |
| Built-in dishwasher, 24 in | 18 of 18 | 8 of 8 | 0 failures, 2 warnings |
| Front-loading washing machine | 25 of 25 | 11 of 11 | 0 failures, 4 warnings |
| 2-slice toaster | 24 of 24 | 11 of 11 | 0 failures, 0 warnings |
| Pedal bin, 30 litres | 18 of 18 | 6 of 6 | 0 failures, 0 warnings |
| Warehouse tote with two attached lids | 16 of 16 | 7 of 7 | 0 failures, 1 warning |
| Kitchen tap with a swivel spout and one lever | 18 of 18 | 9 of 9 | 0 failures, 1 warning |
| Pipe with a ball valve and a gate valve | 19 of 19 | 8 of 8 | 0 failures, 0 warnings |
| Steel toolbox with two latches | 23 of 23 | 11 of 11 | 0 failures, 1 warning |
| Electric range with oven, 30 in | 33 of 33 | 16 of 16 | 0 failures, 0 warnings |
| 14-inch laptop | 14 of 14 | 5 of 5 | 0 failures, 0 warnings |
| Office chair on five casters | 15 of 15 | 5 of 5 | 0 failures, 0 warnings |
| Electrical panel with 12 breakers | 52 of 52 | 31 of 31 | 0 failures, 2 warnings |
| Steel exit door with a push bar | 18 of 18 | 8 of 8 | 0 failures, 2 warnings |
| Bench vise, 4 in jaws | 10 of 10 | 6 of 6 | 0 failures, 0 warnings |
| Wheeled bin, 120 litres | 14 of 14 | 5 of 5 | 0 failures, 2 warnings |
| Electric kettle, 1.7 litres | 17 of 17 | 7 of 7 | 0 failures, 0 warnings |
| Parts rack with nine pull-out bins | 38 of 38 | 21 of 21 | 0 failures, 10 warnings |
| Sliding window with a latch | 13 of 13 | 7 of 7 | 0 failures, 2 warnings |
| Duplex wall outlet with sprung contacts | 47 of 47 | 25 of 25 | 0 failures, 1 warning |
| Grounded plug for the wall outlet | 6 of 6 | 2 of 2 | 0 failures, 0 warnings |
| Loose duplex receptacle with driven screws and break-off tabs | 46 of 46 | 28 of 28 | 0 failures, 1 warning |
| Quarter-inch driver bit that fits the terminal screws | 6 of 6 | 2 of 2 | 0 failures, 0 warnings |
| Solid copper wire, 12 AWG, 300 mm, that bends and stays bent | 11 of 11 | 6 of 6 | 0 failures, 0 warnings |
| Cylindrical battery cell, 46 x 80 mm | 8 of 8 | 2 of 2 | 0 failures, 0 warnings |
| Tray for 20 cylindrical cells | 10 of 10 | 2 of 2 | 0 failures, 1 warning |
| Double-hung window, 36 x 60 in | 19 of 19 | 9 of 9 | 0 failures, 0 warnings |

MuJoCo 4.2.0: 699 of 699. Isaac Sim 5.1.0.rc.19.5, PhysX: 333 of 333, and the same 333 of 333 in Isaac Sim 6.3.0.rc.22.6. The validator's warnings are about vertices that touch between separate solid parts and tiny triangles in the lettering.

`tests_mujoco.json`, `tests_isaac.json` (5.1) and `tests_isaac_6_3.json` hold every measured value and its limit. The validator ran with all its default rules.

Forces and loads are measured in MuJoCo, with set forces and plain blocks as loads, at a time step of 2 ms (1 ms for the driver bit).
The films above are examples, not part of the tests.

The Isaac Sim tests run PhysX on the CPU, at 240 steps a second with the TGS solver. They check that each object
loads and comes to rest, that its joints move through their range and back, and that the entry door stays latched. For the loose
receptacle they also turn its screws out and snap one tab off.

**On the GPU:** 64 copies of each object, 2,112 in all, ran together for 30 seconds in Isaac Sim 5.1 with GPU PhysX on one NVIDIA L4
(TGS, 240 steps a second). We pushed 131 of the 205 joints, up to 12 per object, and left out wheels and other parts that spin freely.
All values stayed finite, and after the same push each joint stands within 3.4% of its range from where it stands on the CPU. The values
are in `tests_isaac_gpu.json`. In Isaac Sim 6.3 we ran 16 copies of each, 528 in all, with the same pushes: each pushed joint stands within 0.1% of
its range from the CPU (`tests_isaac_gpu_6_3.json`).

**MuJoCo Warp:** each of the 33 objects on its own, 1,024 copies at once on one NVIDIA A10G. At rest they agree with MuJoCo on the CPU to 0.0001 (metres or radians).
Under random pushes on every joint all values stay finite, and no joint goes further past a stop than 6.4% of its range. The middle speed is 2.2
million steps a second (`tests_mujoco_warp.json`).

**URDF:** 32 of the 33 objects, on the CPU, in PyBullet (358 of 358 checks) and in Drake (368 of 368). Each file loads with the right mass, joints and
limits and stays where it is, and every hinge and slide goes to both of its stops and no further. The values are in `tests_pybullet.json` and
`tests_drake.json`. The wire is left out: joint friction alone holds its 60 light pieces, which Drake leaves out of URDF files and PyBullet cannot hold.

**SimReady:** all 33 pass `simready-validate` 2026.10.0 against the profile `Robotics-Prop` 5.0.0 with no blocking failure. Each USD file
carries a facing direction, a class label, a Wikidata code, material labels, a thumbnail and the provenance fields. Optional parts of the
profile that they do not cover are grasp points, MDL and OpenPBR materials and a variant per physics engine. `tests_simready.json` has the
list for each object. NVIDIA's runtime benchmark ran in Isaac Sim 6.2, with PhysX and with Newton, on all but the wire: 753 of 768 tests pass, and
[the 15 failures are listed object by object](https://huggingface.co/datasets/mintgg/simready-assets/blob/main/nvidia_benchmark.md). The objects are not in SimReady Central.

## Good to know

- The files hold no floor. Twelve objects are fixed in place: both doors, both windows, the wall outlet, both electrical panels, the
  pipe, the tap, the vise, the dishwasher and the kitchen cabinet. The other 21 are loose and fall unless your scene has a floor. In
  Isaac Sim, add a ground plane. Use a plane, not a box of tens of metres: PhysX rounds contacts on very large boxes, and small objects drift.
- To bolt a loose object down in MuJoCo, delete its free joint. Its doors, drawers and buttons move as before: we tried every one.
- In the URDF files, parts that follow another part use `<mimic>`. Drake follows it, PyBullet ignores it. Drake also leaves out joint friction, so
  doors and casters can creep there: the office chair rolled 33 mm in two seconds. Mesh paths are relative to the file, and RViz needs them as
  `package://` or `file://`. We have not tried Gazebo or RViz.
- Collision shapes are boxes, cylinders, capsules and a few convex hulls (`.obj` files for URDF, because Drake reads no hulls from `.stl`). Drawers, cabinets, the drum, bins and boxes are hollow,
  so objects can go inside. Nothing uses a triangle mesh for collision.
- Friction is set per surface: rubber wheels grip, greased bolts slide.
- Masses come from material density or from typical weights for that kind of product. They were not measured on a real unit.
- Some parts need another part first, as in reality: a lid waits for its latches, a rack for its door. `needs` in `asset.json`
  lists them.
- URDF has no springs or surface friction, so buttons, levers and flaps do not return by themselves there. Both are in `asset.json`.
- In USD, joint friction is a force or torque (`physxJointAxis`, Isaac Sim 5 and 6). Older versions ignore it, so joints move more freely.
- In MuJoCo the two door bolts can also click in by themselves when a door is pushed shut. In USD and URDF a bolt follows its lever
  or push bar only, and the pedal bin's lid follows its pedal only.
- The wall outlet grips the plug with six sprung contacts. In our MuJoCo test it takes about 34 N to push the plug in and 24 N to
  pull it out. In URDF the plug is loose, because URDF has no springs. The outlet's terminal screws turn three times but do not travel.
- The terminal screws of the loose receptacle back out 0.79 mm per turn, up to five turns, like a real 8-32 screw. The driver bit
  fits their cross recess: put its tip on the head and turn. The two side tabs snap off at 0.15 N m in USD (`physics:breakTorque`).
  In MuJoCo they bend at 0.15 N m and stay bent, and in URDF they are fixed. 0.15 N m is an estimate for scored brass, 0.8 mm thick.
- The wire is a chain of 60 short pieces. Each hinge gives at 0.14 N m and stays where it is, an estimate for soft 12 AWG copper. It
  does not spring back and cannot be cut or stripped. In URDF its hinges have friction, which some tools ignore.
- The sashes of the double-hung window stay where you leave them, as with a balance spring. That is done by switching gravity off for
  the two sashes (`gravcomp` in MuJoCo, `disableGravity` in USD). URDF cannot say this, so there the upper sash slides down.
- Not modelled: water and gas, electricity, the magnetic pull of a fridge door, door closers, and soft cushions. The E-stop springs
  back instead of locking, and the toaster's lever does not stay down.

## Need an object that is not here?

[Request it](https://github.com/mintdotgg/mint-simulator-objects/issues/new?template=request-an-object.yml): say what it is, what the robot
should do with it and which simulator you use. We build some of the requests and publish them here under CC0.

**For your own parts, or a whole set, Mint builds to order:** $2,500 a month for 25 objects like these, from a list, photos, drawings or STEP
files, with the same kinds of files and the same tests. Cancel any time, and get a full refund if you reject the first delivery. The rights to
what we make for you go to you. Already have a supplier? [Our acceptance checklist](ACCEPTANCE.md) is free to use: what to write down before an order, and
what to measure when it arrives. [See the plan](https://mint.gg/made-to-order?ref=github-simulator-objects#plans) or write to hello@mint.gg.
