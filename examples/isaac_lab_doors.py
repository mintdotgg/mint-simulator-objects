"""256 doors at once in Isaac Lab: each stays shut at a 60 N pull until its lever is turned, then opens.

  pip install "isaaclab[ovphysx]==3.1.0" --extra-index-url https://pypi.nvidia.com
  python examples/isaac_lab_doors.py --num_envs 256

The forces stand in for a hand. Put your robot there instead. Tested with Isaac Lab 3.1.0 and its PhysX backend on one NVIDIA L4. Isaac Sim is not needed."""
import argparse
import math
import os
import time

from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--num_envs", type=int, default=256)
parser.add_argument("--physics", default="ovphysx")
add_launcher_args(parser)
args = parser.parse_args()

import torch  # noqa: E402

import isaaclab.sim as sim_utils  # noqa: E402
from isaaclab.assets import ArticulationCfg, AssetBaseCfg  # noqa: E402
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg  # noqa: E402
from isaaclab.utils import configclass  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
DOOR = os.path.join(HERE, "..", "objects", "door_lever_36x80", "door_lever_36x80.usda")


@configclass
class Doors(InteractiveSceneCfg):
    ground = AssetBaseCfg(prim_path="/World/ground", spawn=sim_utils.GroundPlaneCfg())
    # No actuators: the springs, friction and limits in the file stay as they are.
    door = ArticulationCfg(prim_path="{ENV_REGEX_NS}/Door", spawn=sim_utils.UsdFileCfg(usd_path=os.path.abspath(DOOR)), actuators={})


def main():
    cfg = sim_utils.SimulationCfg(dt=1 / 240)
    with launch_simulation(cfg, args):
        sim = sim_utils.SimulationContext(cfg)
        scene = InteractiveScene(Doors(num_envs=args.num_envs, env_spacing=2.5))
        sim.reset()
        door = scene["door"]
        lever, hinge = door.find_bodies("lever")[0], door.find_joints("door_hinge")[0][0]

        def hand(seconds, pull, turn):
            """Pull at the lever with `pull` newtons, straight out of the door, and turn it with `turn` newton metres."""
            force = torch.zeros(args.num_envs, 1, 3, device=sim.device)
            torque = torch.zeros_like(force)
            force[..., 1], torque[..., 1] = pull, -turn  # in the lever's own frame, so both follow the door as it swings
            for _ in range(int(seconds * 240)):
                door.permanent_wrench_composer.set_forces_and_torques_index(forces=force, torques=torque, body_ids=lever)
                scene.write_data_to_sim()
                sim.step(render=False)
                scene.update(1 / 240)
            return door.data.joint_pos.torch[:, hinge] * 180 / math.pi  # how far each door is open, in degrees

        n, start = args.num_envs, time.time()
        hand(1.0, 0, 0)
        shut = hand(3.0, 60, 0)
        print(f"lever at rest, 60 N pull: {int((shut < 1).sum())} of {n} doors stay shut, the widest is open {float(shut.max()):.2f} degrees", flush=True)
        hand(1.0, 0, 0)
        opened = hand(3.0, 14, 3.2)
        print(f"lever turned, 14 N pull: {int((opened > 60).sum())} of {n} doors are open, the narrowest at {float(opened.min()):.0f} degrees", flush=True)
        print(f"8 seconds with {n} doors took {time.time() - start:.0f} seconds", flush=True)


if __name__ == "__main__":
    main()
