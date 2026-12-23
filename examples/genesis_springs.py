"""python examples/genesis_springs.py [object] [--show]: one object in the Genesis simulator, with its springs set right.

    pip install genesis-world mujoco

Genesis 1.7.0 reads from an MJCF file how stiff a spring is, but not where it rests (springref). Without the step below, sprung parts sag.
With it, 27 of the 33 objects rest and move as they do in MuJoCo (tests_genesis.json). Not among them: the two doors with latches, the pedal bin and
the valves, because Genesis does not read the tendons that let one part drive another; the double-hung window, whose lock does not turn; and the loose
receptacle, which does not load."""
import json
import sys

import genesis as gs
import mujoco

name = next((a for a in sys.argv[1:] if not a.startswith("-")), "toaster_2slice")
path = f"objects/{name}/{name}.xml"

gs.init(backend=gs.cpu, logging_level="warning")
scene = gs.Scene(sim_options=gs.options.SimOptions(dt=0.002), show_viewer="--show" in sys.argv)
if not json.load(open(f"objects/{name}/asset.json"))["fixed"]:
    scene.add_entity(gs.morphs.Plane())                  # loose objects need a floor, the others are fixed in place
obj = scene.add_entity(gs.morphs.MJCF(file=path))
scene.build()

model = mujoco.MjModel.from_xml_path(path)
dofs, preload = [], []
for joint in obj.joints:
    if joint.n_dofs != 1 or not model.joint(joint.name).stiffness[0]:
        continue
    dofs += list(joint.dofs_idx_local)
    preload.append(model.joint(joint.name).stiffness[0] * model.qpos_spring[model.joint(joint.name).qposadr[0]])

for _ in range(1000):                                    # two seconds
    if dofs:
        obj.control_dofs_force(preload, dofs)            # a steady force of stiffness times springref is the same as the spring's rest position
    scene.step()

for joint in obj.joints:
    if joint.n_dofs == 1:
        print(f"{joint.name:32s} {float(obj.get_dofs_position(joint.dofs_idx_local)[0]):8.4f}")
