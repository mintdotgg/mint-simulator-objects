"""hand.py: robot hands that hold the plug, for the tests.

Hand     carries the plug along a straight path. The path starts and ends where somebody THINKS the socket is: an error in the estimated place of the socket shifts and turns the whole path.
         The plug hangs in the hand on springs, sideways, up and down and for the three turns, with the middle of the grip as their centre:
           soft    200 N/m and 10 N m/rad: the defaults of the Cartesian impedance example of franka_ros (franka_example_controllers/cfg/compliance_param.cfg)
           stiff   20,000 N/m and 300 N m/rad: our stand-in for an arm in position control with a firm grip. 300 N m/rad is the most that libfranka's setCartesianImpedance accepts
         The arm carries the weight of the plug. The push stops at a limit, 80 N unless another is given.
gripper  two flat pads that hold the plug by friction alone."""
import math
import mujoco as mj
import uk_plug as U
HANDS = dict(soft=(200.0, 10.0), stiff=(20000.0, 300.0)); KG = 0.7               # mass of the hand
X0 = -26.0                                                                      # start of the path: the earth pin 3 mm in front of the face


def quat(roll, pitch, yaw):
    """Degrees. roll: about the way in. pitch > 0: the plug looks down, its top comes first. yaw > 0: the plug looks to the left."""
    a, b, c = (math.radians(v)/2 for v in (roll, pitch, yaw)); ca, sa, cb, sb, cc, sc = math.cos(a), math.sin(a), math.cos(b), math.sin(b), math.cos(c), math.sin(c)
    return (ca*cb*cc + sa*sb*sc, sa*cb*cc - ca*sb*sc, ca*sb*cc + sa*cb*sc, ca*cb*sc - sa*sb*cc)


def holder(kind, y=0.0, z=0.0, roll=0.0, pitch=0.0, yaw=0.0, x=0.0):
    k, t = HANDS[kind] if isinstance(kind, str) else kind; h = f'{-(U.BASE + U.GRIP[3])/2e3:g} 0 0'; I = 0.0012; c, ct = 1.4*math.sqrt(k*KG), 1.4*math.sqrt(t*I)
    J = "".join(f'<joint name="give_{n}" type="slide" axis="{a}" stiffness="{k:g}" damping="{c:.4g}"/>' for n, a in (("y", "0 1 0"), ("z", "0 0 1"))) + "".join(f'<joint name="give_{n}" type="hinge" axis="{a}" pos="{h}" stiffness="{t:g}" damping="{ct:.4g}"/>' for n, a in (("roll", "1 0 0"), ("pitch", "0 1 0"), ("yaw", "0 0 1")))
    return f'''    <body name="hand" pos="{U.g(x/1e3, y/1e3, z/1e3)}" quat="{U.g(*quat(roll, pitch, yaw))}" gravcomp="1"><inertial mass="0.05" pos="0 0 0" diaginertia="1e-5 1e-5 1e-5"/><joint name="hand" type="slide" axis="1 0 0"/>
    <body name="wrist" gravcomp="1"><inertial mass="{KG}" pos="{h}" diaginertia="{I} {I} {I}"/>{J}
{{plug}}</body></body>'''


ACT = '\n  <actuator><position name="push" joint="hand" kp="20000" kv="240" forcerange="{0:g} {1:g}"/>{2}</actuator>'


def slider(start=-40.0):
    """A soft hand holds the plug 40 mm in front of the socket. The control "push" is how far the hand has come, in metres: 0 to 0.043."""
    return U.mjcf(holder=holder("soft", x=start), scene=True, more=ACT.format(-80, 80, "").replace("forcerange", f'ctrlrange="0 {(3 - start)/1e3:g}" forcerange'))


class Hand:
    def __init__(s, kind="soft", x=X0, push=80.0, dt=0.0002, err=None, looks=False, **k):
        s.start(U.mjcf(holder=holder(kind, **(err or {})), dt=dt, more=ACT.format(-push, push, ""), looks=looks, **k), x)

    def start(s, xml, x): s.m = mj.MjModel.from_xml_string(xml); s.d = mj.MjData(s.m); s.d.joint("hand").qpos[0] = s.d.ctrl[0] = x/1e3; mj.mj_forward(s.m, s.d); s.log, s.f = [], 0.0

    def go(s, to, speed=20.0, rest=0.0, every=0.001, log=False, until=None, aim=None):
        """Leads the hand to a place in mm. log keeps (mm left, force of the hand through a 5 ms filter, shutters mm, what the pins touch). until: stops when it returns True.
        aim: moves the middle of the springs meanwhile, for example dict(give_y=(0.004, 0))"""
        m, d = s.m, s.d; n = max(1, round(every/m.opt.timestep)); h = n*m.opt.timestep; x0 = d.ctrl[0]*1e3; T = abs(to - x0)/speed; a = h/(0.005 + h); N = int(round((T + rest)/h))
        for i in range(N):
            d.ctrl[0] = (x0 + (to - x0)*min(1.0, (i + 1)*h/T if T else 1.0))/1e3
            for j, (u, w) in (aim or {}).items(): m.qpos_spring[m.joint(j).qposadr[0]] = u + (w - u)*(i + 1)/N
            mj.mj_step(m, d, nstep=n); s.f += a*(float(d.actuator_force[0]) - s.f)
            if log: s.log.append((-float(U.pose(m, d)[0][0]), s.f, U.shutter_mm(m, d), U.touching(m, d)))
            if until and until(s): break
        return s

    def pull(s, F, sec):
        """A steady pull (or push, if negative) on the plug itself, against the way in."""
        b = s.m.body("plug").id
        for _ in range(int(round(sec/s.m.opt.timestep))): s.d.xfrc_applied[b, 0] = -F; mj.mj_step(s.m, s.d)
        s.d.xfrc_applied[b, 0] = 0; return s

    left = lambda s: U.left_mm(*U.pose(s.m, s.d))
    status = lambda s: U.status(s.m, s.d)
    side = lambda s: float(sum(v*v for v in (s.m.joint(j).stiffness[0]*s.d.joint(j).qpos[0] for j in ("give_y", "give_z")))**0.5)        # force of the hand across the way in, N


class Gripper(Hand):
    """Two pads, 14 x 20 mm, that press on the flat sides of the grip. Nothing else holds the plug."""
    def __init__(s, squeeze=70.0, mu=0.8, push=80.0, dt=0.0002, x=X0, **k):
        w = U.GRIP[0]/1e3; h = -(U.BASE + U.GRIP[3])/2e3
        F = "".join(f'<body name="finger_{n}" pos="{h:g} {q*(w + 0.0045):g} 0" gravcomp="1"><inertial mass="0.05" pos="0 0 0" diaginertia="1e-5 1e-5 1e-5"/><joint name="finger_{n}" type="slide" axis="0 {-q} 0" range="-0.02 0.01" damping="20"/><geom name="pad_{n}" class="hit" type="box" size="0.007 0.004 0.010" friction="{mu:g} 0.005 0.0001" priority="2"/></body>' for n, q in (("l", 1), ("r", -1)))
        s.start(U.mjcf(x=x, dt=dt, looks=False, more=ACT.format(-push, push, "".join(f'<motor joint="finger_{n}"/>' for n in "lr")), **k).replace("  </worldbody>", f'    <body name="hand" gravcomp="1"><inertial mass="{KG}" pos="{h:g} 0 0" diaginertia="0.0012 0.0012 0.0012"/><joint name="hand" type="slide" axis="1 0 0"/>{F}</body>\n  </worldbody>'), x)
        s.d.ctrl[1:] = squeeze; s.go(x, rest=0.05)

    slip = lambda s: float(s.d.joint("hand").qpos[0]*1e3 - U.pose(s.m, s.d)[0][0])         # how far the plug has slid in the pads, mm


if __name__ == "__main__": open("uk_plug_hand.xml", "w").write(slider())
