"""drawer.py: a lab bench drawer as MJCF and URDF. Every joint value is a parameter, so a measured drawer can be written into it.
Metres, kilograms, newtons. X is the way it opens. General dimensions, no maker's product."""
W, D, H, T, TRAVEL = 0.420, 0.480, 0.140, 0.0125, 0.400              # drawer box: width, depth, height, wall; how far it opens
P0 = dict(mass=4.0, friction=3.0, damping=6.0, travel=TRAVEL)        # starting values, before anything is measured


def boxes():
    """(link, name, half sizes, centre, colour). The drawer's own frame sits at the middle of its front, on the floor of the opening."""
    s = 0.018; w, h, d = W + 0.030, H + 0.040, D + 0.020; c = "0.86 0.87 0.88 1"; f = "0.20 0.33 0.45 1"; m = "0.72 0.73 0.75 1"
    yield from (("cabinet", "side_l", (d/2, s/2, h/2 + s), (-d/2, w/2 + s/2, h/2), c), ("cabinet", "side_r", (d/2, s/2, h/2 + s), (-d/2, -w/2 - s/2, h/2), c),
                ("cabinet", "bottom", (d/2, w/2, s/2), (-d/2, 0, -s/2), c), ("cabinet", "top", (d/2, w/2, s/2), (-d/2, 0, h + s/2), c), ("cabinet", "back", (s/2, w/2 + s, h/2 + s), (-d - s/2, 0, h/2), c))
    z = 0.012
    yield from (("drawer", "front", (0.010, w/2 + s - 0.002, h/2 + s - 0.002), (0.0115, 0, h/2), f), ("drawer", "floor", (D/2, W/2, T/2), (-D/2, 0, z + T/2), m),
                ("drawer", "wall_l", (D/2, T/2, H/2), (-D/2, W/2 - T/2, z + H/2), m), ("drawer", "wall_r", (D/2, T/2, H/2), (-D/2, -W/2 + T/2, z + H/2), m), ("drawer", "wall_back", (T/2, W/2 - T, H/2), (-D + T/2, 0, z + H/2), m),
                ("drawer", "post_l", (0.016, 0.005, 0.005), (0.037, 0.064, h/2), m), ("drawer", "post_r", (0.016, 0.005, 0.005), (0.037, -0.064, h/2), m), ("drawer", "handle", (0.006, 0.069, 0.006), (0.056, 0, h/2), m))


g = lambda *v: " ".join(f"{x:.6g}" for x in v)


def inertia(mass):
    """Centre of mass and inertia of the drawer box, as if its mass were spread evenly over its parts."""
    B = [(s, p) for l, _, s, p, _ in boxes() if l == "drawer"]; V = [8*a*b*c for (a, b, c), _ in B]; k = mass/sum(V)
    com = [sum(v*p[i] for v, (_, p) in zip(V, B))/sum(V) for i in range(3)]; I = [0.0]*3
    for v, (s, p) in zip(V, B):
        for i in range(3):
            j, l = (i + 1) % 3, (i + 2) % 3; I[i] += k*v*((s[j]**2 + s[l]**2)/3 + (p[j] - com[j])**2 + (p[l] - com[l])**2)
    return com, I


def mjcf(p):
    com, I = inertia(p["mass"]); G = {"cabinet": "", "drawer": ""}
    for l, n, s, c, rgba in boxes(): G[l] += f'\n      <geom name="{n}" type="box" size="{g(*s)}" pos="{g(*c)}" rgba="{rgba}" class="{l}"/>'
    return f'''<mujoco model="lab_drawer">
  <compiler angle="radian"/>
  <option timestep="0.001" integrator="implicitfast"/>
  <default><default class="cabinet"><geom contype="1" conaffinity="1" friction="0.5 0.005 0.0001"/></default><default class="drawer"><geom contype="1" conaffinity="1" friction="0.5 0.005 0.0001"/></default></default>
  <worldbody>
    <body name="cabinet">{G["cabinet"]}
      <body name="drawer">
        <inertial pos="{g(*com)}" mass="{p["mass"]:.6g}" diaginertia="{g(*I)}"/>
        <joint name="slide" type="slide" axis="1 0 0" limited="true" range="0 {p["travel"]:.6g}" frictionloss="{p["friction"]:.6g}" damping="{p["damping"]:.6g}" solreflimit="0.004 1" solreffriction="0.004 1"/>
        <site name="grip" pos="{g(0.056, 0, (H + 0.040)/2)}" size="0.004" rgba="1 0 0 0"/>{G["drawer"]}
      </body>
    </body>
  </worldbody>
  <contact><exclude body1="cabinet" body2="drawer"/></contact>
</mujoco>
'''


def urdf(p):
    com, I = inertia(p["mass"]); L = {"cabinet": "", "drawer": f'\n    <inertial><origin xyz="{g(*com)}"/><mass value="{p["mass"]:.6g}"/><inertia ixx="{I[0]:.6g}" iyy="{I[1]:.6g}" izz="{I[2]:.6g}" ixy="0" ixz="0" iyz="0"/></inertial>'}
    for l, n, s, c, rgba in boxes():
        b = f'<origin xyz="{g(*c)}"/><geometry><box size="{g(*(2*x for x in s))}"/></geometry>'; L[l] += f'\n    <visual>{b}<material name="{n}_colour"><color rgba="{rgba}"/></material></visual>\n    <collision>{b}</collision>'
    return f'''<?xml version="1.0"?>
<robot name="lab_drawer">
  <link name="cabinet">{L["cabinet"]}
  </link>
  <link name="drawer">{L["drawer"]}
  </link>
  <joint name="slide" type="prismatic"><parent link="cabinet"/><child link="drawer"/><axis xyz="1 0 0"/><limit lower="0" upper="{p["travel"]:.6g}" effort="200" velocity="2"/><dynamics friction="{p["friction"]:.6g}" damping="{p["damping"]:.6g}"/></joint>
</robot>
'''


def write(p, name="lab_drawer"):
    open(name + ".xml", "w").write(mjcf(p)); open(name + ".urdf", "w").write(urdf(p))


if __name__ == "__main__": write(P0)
