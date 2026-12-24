"""endings.py: one right ending and seven wrong ones that look right in a picture. CC0 1.0 (public domain).

Each ending is set up, then left alone for a second, so that only states that really stand still count. use() then does what a technician does next, to show that every refusal has a reason:
slide the server, touch the stop bracket, nudge the bar, take the hand away.

    python endings.py        prints what the check says about each of them, and what happens in use
"""
import math
import numpy as np, mujoco as mj
import cable_arm as ca, success as su
from rig import Rig, pull
from scripted_run import hand, ACT, EQ

LIFT = math.asin((ca.TOOTH_H - ca.CATCH_LOW + 0.03)/(ca.CATCH_FACE - ca.CATCH_AXIS[0]))                          # turn of the catch when its tip stands on top of the tooth
SHORT = 1.3                                                                                                      # mm that a clip is short of home when its catch is put on the tooth's flat top (it settles at 1.3 to 1.4)

ENDINGS = dict(
    right=("everything fitted", {}),
    inner_not_latched=("the inner clip is a good 1 mm short, its catch rides on the tooth", dict(inner=SHORT)),
    outer_not_latched=("the outer clip is a good 1 mm short, its catch rides on the tooth", dict(outer=SHORT)),
    upside_down=("the arm lies upside down, hinge end on the bar, clip end on top of the rails", dict(flip=True)),
    bar_not_locked=("the support bar is 5 mm short, its plunger is still pressed down", dict(bar=5.0)),
    stop_not_locked=("the stop bracket stands 8 degrees from shut and has not sprung up", dict(stop=8.0)),
    hand_still_on=("a gripper still holds the outer basket", dict(hold=True)),
    hinge_end_beside_bar=("both clips are on, but the bar hangs 12 degrees open and the hinge end hangs free", dict(bar_open=12.0)),
)


def make(name, settle=1.0, **over):
    """Builds one ending and lets it settle. Returns the rig."""
    w = ENDINGS[name][1]; hold = w.get("hold"); s = Rig.__new__(Rig); s.m = mj.MjModel.from_xml_string(ca.mjcf(extra=(hand("L") if hold else "").replace("PAD", "0.9"), tail="  " + (ACT[:ACT.index('<position name="Rx"')] + "</actuator>\n") if hold else "", eq=EQ[:EQ.index("<joint joint1=\"Rb\"")] if hold else "", **over)); s.d = mj.MjData(s.m); s.dt = s.m.opt.timestep; s.weight = 9.81*sum(s.m.body(n).mass[0] for n in su.ARM)
    st = {}; e = np.array(ca.ELBOW)
    if "inner" in w or "outer" in w:                                                                             # a clip that is short moves its hinge back; the elbow follows from the two lengths
        I, O = np.array(ca.INNER_PIVOT) - [w.get("inner", 0), 0], np.array(ca.OUTER_PIVOT) - [w.get("outer", 0), 0]; E, yi, yo = triangle(I, O); st = dict(elbow_xy=E, yaw=yi, open_deg=yo - yi, inner_clip=math.radians(-yi), outer_clip=math.radians(-yo)); st.update({c + "_catch": LIFT for c in ("inner", "outer") if c in w})
    if "bar" in w: st.update(bar_deg=math.degrees(w["bar"]/440), plunger=-0.0043)
    if "bar_open" in w: st.update(bar_deg=w["bar_open"])
    if "stop" in w: st.update(stop_deg=w["stop"], stop_slide=-0.0028)
    if w.get("flip"): c, z = math.cos(0.046), math.sin(0.046); st = dict(elbow_xy=e, quat=(0, 0, c, z), z=ca.BAR_TOP + ca.BASKET_H/2 + 1.2)      # turned over about its long axis (180 degrees) and tilted 5.3 degrees: the clip end lies on top of the rails
    if hold:                                                                                                     # the fingers pinch the rear wall of the outer basket: across its whole width they cannot hold it, only 5 mm are free between the folded baskets
        for a, v in dict(x=0.34325, y=0.095, z=0.0720, w=0.0, a=0.0018, b=0.0018).items(): s.d.qpos[s.m.joint("L" + a).qposadr[0]] = v
        s.d.ctrl[:] = [0.34325, 0.095, 0.0705, 0.0, 0.0]
    ca.put(s.m, s.d, **st); s.run(settle); return s


def triangle(I, O):
    """Where the elbow is, for given places of the two clip hinges (mm), and how far the two baskets have turned from the fitted pose (degrees)."""
    I0, O0, E0 = np.array(ca.INNER_PIVOT), np.array(ca.OUTER_PIVOT), np.array(ca.ELBOW); a, b = np.linalg.norm(I0 - E0), np.linalg.norm(O0 - E0); D = np.linalg.norm(O - I); u = (O - I)/D; x = (D*D + a*a - b*b)/2/D; h = math.sqrt(max(a*a - x*x, 0)); n = np.array([u[1], -u[0]]); E = min((I + x*u + h*n, I + x*u - h*n), key=lambda q: np.linalg.norm(q - E0) if D < 200 else q[1])
    ang = lambda v: math.degrees(math.atan2(v[1], v[0])); return E, ang(I - E) - ang(I0 - E0), ang(O - E) - ang(O0 - E0)


def judge(s, seconds=1.1):
    """Watches the state for a little over a second, as the task's rules ask. Gives (score, reason, score by the published rules without the two that we added)."""
    T, P = su.Trial(), su.Trial(ours=False)
    for i in range(int(seconds*20) + 1): S = s.S(); h = su.hands_gap(s.m, s.d); T.add(s.d.time, S, h); P.add(s.d.time, S, h); s.run(0.05)
    r, reason = T.result(); return r, reason if r == 0 and "held" not in reason else su.why(S), P.result()[0]


def use(s, name):
    """What the next person finds."""
    if name in ("inner_not_latched", "outer_not_latched"): side = name[:5]; g = pull(s, side, (-15.0, 0, 0), 0.8); return f"a pull of 15 N takes the clip {g:.0f} mm back off its tab (a clip that is on gives 0.4 mm at 100 N)"
    if name in ("right", "upside_down"): r = su.slide_test(s.m, s.d, seconds=2.0); return f"server out 600 mm and back: the arm follows, at most {r['pull_N']} N" if r["ok"] else "the server slides out without the arm: no clip is on a tab"
    if name == "bar_not_locked": return f"10 N on the bar's end moves it {_nudge(s, 'bar', (-10.0, 0, 0), (ca.BAR_X[1], -200, 57)):.0f} mm away"
    if name == "stop_not_locked": return f"3 N on the stop bracket swings it {_nudge(s, 'stop_bracket', (-3.0, 0, 0), (333, -180, 78)):.0f} mm open"
    if name == "hand_still_on": return "the hand carries the arm: whether it stays by itself is not known yet"
    return "the hinge end has nothing under it"


def _nudge(s, body, F, at, sec=0.6):
    p = s.at(body, at)
    for _ in range(int(sec/s.dt)): s.force(body, np.array(F), at); s.step()
    return float(np.linalg.norm(s.at(body, at) - p))


if __name__ == "__main__":
    for n, (text, _) in ENDINGS.items(): s = make(n, timestep=0.0004); r, reason, pub = judge(s); print(f"{n:22s} score {r:.2f}  (published rules alone {pub:.2f})  {reason}\n{'':24s}{use(s, n)}")
