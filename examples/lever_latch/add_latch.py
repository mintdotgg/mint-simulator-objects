"""python add_latch.py environment_arm_lever.xml environment_arm_latch.xml
Adds a working latch to the lever door in Rainbow Robotics' public RBQ scene: a bolt in the door's edge, two strike plates on the frame, and one equality that ties the bolt to the lever.
Lever level: the bolt stands 14 mm out, between the plates, and the door stays shut. Lever turned 40 degrees or more, either way: the bolt is in and the door swings. Nothing in the original file is changed, only added.
The bolt has no slope, so the door latches when it is closed with the lever turned, not when it is slammed."""
import math, re, sys
EDGE, X, OUT, B = -0.15759, 0.0242, 0.014, 0.005                     # free edge and plane of the leaf in the file's own frame; how far the bolt stands out; half its thickness
FREE = math.radians(40); K = (OUT + 0.001)/FREE**2                   # the bolt follows the square of the lever's angle: both directions open, and a push on the bolt cannot turn the lever
GAP, P = 0.0005, 0.005                                               # play on each side of the bolt, half thickness of a plate
BOLT = f'''
                    <!-- Latch: a bolt in the free edge of the leaf, driven by the lever (see <equality>) -->
                    <body name="latch_bolt" pos="0 {EDGE:.5f} 0">
                        <inertial mass="0.08" pos="0 0.006 0" diaginertia="0.00002 0.00002 0.00002"/>
                        <joint name="latch_joint" type="slide" axis="0 1 0" range="-0.002 0.036" limited="true" damping="4" armature="0.01"/>
                        <geom name="latch_bolt_geom" type="box" size="{B} {(OUT + 0.026)/2:.4f} 0.010" pos="0 {(0.026 - OUT)/2:.4f} 0" rgba="0.75 0.76 0.78 1" friction="0.2 0.005 0.0001" solref="0.004 1" contype="1" conaffinity="1"/>
                    </body>
'''
s = lambda n, e: f'                <geom name="latch_strike_{n}" type="box" size="{P} 0.012 0.03" pos="{X + e*(B + GAP + P):.5f} {EDGE - 0.004 - 0.012:.5f} 0" rgba="0.75 0.76 0.78 1" friction="0.2 0.005 0.0001" solref="0.004 1" contype="1" conaffinity="1"/>\n'
EQ = f'''
    <!-- Lever angle a (rad) pulls the bolt in by {K:.5f}*a*a metres -->
    <equality>
        <joint name="latch_follows_lever" joint1="latch_joint" joint2="lever_joint" polycoef="0 0 {K:.6f} 0 0" solref="0.004 1"/>
    </equality>
'''


def patch(t):
    assert "latch_bolt" not in t, "this file has the latch already"; a = '<body name="door_link"'; k = '<body name="knob_link"'; assert t.count(a) == 1 and t.count(k) == 1 and "<equality" not in t, "not the file this was written for"
    t = t.replace(k, BOLT.strip("\n").lstrip() + "\n                    " + k); t = t.replace(a, (s("in", -1) + s("out", 1)).lstrip() + "                " + a); i = t.rindex("</mujoco>"); return t[:i] + EQ.lstrip("\n") + t[i:]


if __name__ == "__main__": open(sys.argv[2], "w", encoding="utf-8").write(patch(open(sys.argv[1], encoding="utf-8").read())); print("written", sys.argv[2])
