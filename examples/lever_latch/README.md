# A latch for the lever door in Rainbow Robotics' public RBQ scene

The scene [`environment_arm_lever.xml`](https://github.com/RainbowRobotics/RBQ/blob/main/resources/model/RB1/configs/environment_arm_lever.xml) has a door with a lever.
The lever turns, but nothing ties it to the door, so the door also opens when nobody touches the lever. `add_latch.py` adds a bolt, two strike plates and one equality to your own copy.
It changes nothing that is there. Their file is not included here.

```bash
python add_latch.py environment_arm_lever.xml environment_arm_latch.xml
```

Measured in MuJoCo 4.2 in their complete scene, with the robot in it (held still) and the force at the lever:

| | Largest swing of the door |
| --- | --- |
| Original, 5 N, lever not touched | 55 degrees |
| With the latch, 5, 60 and 200 N, pulled and pushed, lever not touched | under 0.1 degrees |
| With the latch, 60 N, lever turned only 20 degrees | under 0.1 degrees |
| With the latch, 5 N, lever turned 45 degrees, up or down | 54 degrees |

**Limits.** The bolt has no slope: the door latches when it is closed with the lever turned, not when it is slammed. The robot's hand was not tested on the lever.
The missing latch may be on purpose, as a simple first task. Tested with release v1.2612.1 (December 11, 2026). `test_latch.py` repeats every number.
