"""hand.py: a light robot arm that holds a slice, carries it down into a slot and lets go. Six position actuators with a limited force, no control tricks: it goes straight down where it believes the slot is."""
import math, numpy as np, mujoco as mj, toaster as t

ARM = dict(light=(500.0, 10.0), stiff=(2000.0, 50.0))         # [E] stiffness at the hand, N/m and N m/rad: a light arm like those of a two-arm table station, and a firmer one
FMAX, SPEED = 20.0, 0.10                                      # N, m/s


def hand(x, y, z, K, Kr, name="slice"):
    """a hand on six joints at (x, y, z), welded to the upper edge of the slice"""
    j = "".join(f'<joint name="h{a}" type="{q}" axis="{v}" armature="{r}"/>' for a, q, v, r in (("x", "slide", "1 0 0", 0), ("y", "slide", "0 1 0", 0), ("z", "slide", "0 0 1", 0), ("c", "hinge", "0 0 1", 0.002), ("b", "hinge", "0 1 0", 0.002), ("a", "hinge", "1 0 0", 0.002)))
    act = "".join(f'<position name="h{a}" joint="h{a}" kp="{K}" kv="{2 * 0.9 * math.sqrt(K * 0.5):.4g}" forcerange="{-FMAX} {FMAX}"/>' for a in "xyz") + "".join(f'<position name="h{a}" joint="h{a}" kp="{Kr}" kv="{2 * 0.9 * math.sqrt(Kr * 0.0025):.4g}" forcerange="-3 3"/>' for a in "cba")
    b = f'<body name="hand" pos="{t.mm(x, y, z)}" gravcomp="1">{j}<geom type="box" size="0.02 0.02 0.02" mass="0.5" contype="0" conaffinity="0" group="4"/></body>'
    return b, f'<equality><weld name="grip" body1="hand" body2="{name}" solref="0.004 1"/></equality>', act


def finger(x, z):
    """a fingertip above the lever, on one slide with a limited force"""
    return f'<body name="finger" pos="{t.mm(x, 0, z)}" gravcomp="1"><joint name="fz" type="slide" axis="0 0 -1" armature="0.2"/><geom type="capsule" fromto="0 -0.008 0 0 0.008 0" size="0.007" mass="0.1" class="contact"/></body>', f'<position name="fz" joint="fz" kp="3000" kv="60" forcerange="-25 25"/>'


def world(S=t.SLOT, mu=None, kind="lips", slice_kind="round", arm="light", side=-1, visual=False, free=False, slices=1, press=False):
    """toaster, slice and hand; the slice hangs in the hand above slot `side`, its lower edge 12 mm above the rim; slices=2 puts a second one into the other slot, press=True adds the fingertip"""
    H = t.SIZE[2]; y = side * S["pitch"] / 2; h = t.SLICE[1] / 2; b, w, a = hand(0, y, H + 12 + 2 * h - 5, *ARM[arm]); L = t.size(S)[0] / 2
    if press: q = finger(L + 14, H - S["depth"] + 22 + 7 + 7 + 10); b += q[0]; a += q[1]
    if slices > 1: b += t.a_slice("slice2", (0, -y, H - S["depth"] + h + 1), mu=mu, kind=slice_kind, visual=visual)
    s = t.model(t.toaster(S, mu, kind, visual, free) + "\n" + t.a_slice(pos=(0, y, H + 12 + h), mu=mu, kind=slice_kind, visual=visual) + b, visual, w); return mj.MjModel.from_xml_string(s.replace("</actuator>", a + "</actuator>"))


class Run:
    def __init__(s, m, S=t.SLOT):
        s.m, s.d, s.S = m, mj.MjData(m), S; s.sl = m.body("slice").id; s.to = {m.body("toaster").id, m.body("lever").id}; s.A = {a: m.actuator("h" + a).id for a in "xyzcba"} if any(m.actuator(i).name == "hx" for i in range(m.nu)) else {}; s.h = t.SLICE[1] / 2000; s.up = (t.SIZE[2] - S["depth"]) / 1000; s.f = np.zeros(6); s.q = [m.joint("h" + a).qposadr[0] for a in "xyzcba"] if s.A else []
    def start(s, dx, dy, roll, lean, turn):
        """the error: along and across the slot (m), roll in the plane of the slice, lean across the slot, turn about the vertical (rad); both hand and slice start there"""
        m, d = s.m, s.d; mj.mj_resetData(m, d)
        for a, v in zip("xyzcba", (dx, dy, 0, turn, roll, lean)): d.qpos[m.joint("h" + a).qposadr[0]] = v; d.ctrl[s.A[a]] = v
        mj.mj_kinematics(m, d); R = d.body("hand").xmat.reshape(3, 3); p = d.body("hand").xpos + R @ np.array([0, 0, 0.005 - s.h]); k = m.joint("slice_free").qposadr[0]; d.qpos[k:k + 3] = p; q = np.zeros(4); mj.mju_mat2Quat(q, R.reshape(-1)); d.qpos[k + 3:k + 7] = q; low = min((p + R @ np.array([x * t.SLICE[0] / 2000, 0, -s.h]))[2] for x in (-1, 1)); lift = t.SIZE[2] / 1000 + 0.012 - low; d.qpos[k + 2] += lift; d.qpos[m.joint("hz").qposadr[0]] = lift; d.ctrl[s.A["z"]] = lift; mj.mj_forward(m, d); s.z0 = lift
    def push(s):
        """what the toaster pushes against the slice, upwards, N"""
        d = s.d; F = 0.0
        for i in range(d.ncon):
            c = d.contact[i]; a, b = s.m.geom_bodyid[c.geom1], s.m.geom_bodyid[c.geom2]
            if s.sl in (a, b) and (a in s.to or b in s.to): mj.mj_contactForce(s.m, d, i, s.f); F += (1 if b == s.sl else -1) * (c.frame.reshape(3, 3).T @ s.f[:3])[2]
        return F
    def standing(s, name="slice"):
        """how far the upper edge of a slice stands above the rim, mm"""
        b = s.d.body(name); R = b.xmat.reshape(3, 3); T = s.d.body("toaster"); return 1000 * (min((b.xpos + R @ np.array([x * t.SLICE[0] / 2000, 0, s.h]))[2] for x in (-1, 1)) - T.xpos[2]) - t.SIZE[2]
    def low(s):
        """how far the middle of the slice's lower edge still stands above the carriage, mm"""
        b = s.d.body("slice"); return 1000 * (b.xpos[2] - s.h * b.xmat[8] - s.d.body("toaster").xpos[2] - s.up + s.d.joint("lever").qpos[0])
    def lean(s): return math.degrees(math.acos(min(1, abs(s.d.body("slice").xmat.reshape(3, 3)[2, 2]))))
    def insert(s, err):
        """goes down until the slice should stand 4 mm above the carriage; returns the height it has left, mm, and the largest push, N (still held)"""
        s.start(*err); m, d = s.m, s.d; end = s.z0 - (t.SIZE[2] / 1000 + 0.012 - s.up - 0.004); z = s.z0; F = 0.0; n = 0
        while n < 100:
            z = max(end, z - SPEED * m.opt.timestep); n += z <= end; d.ctrl[s.A["z"]] = z; mj.mj_step(m, d); F = max(F, s.push())
        return s.low(), F
    def step(s, T, each=None):
        for i in range(int(T / s.m.opt.timestep)): each and each(i * s.m.opt.timestep); mj.mj_step(s.m, s.d)
    def release(s): s.d.eq_active[0] = 0; s.d.ctrl[s.A["z"]] += 0.12
