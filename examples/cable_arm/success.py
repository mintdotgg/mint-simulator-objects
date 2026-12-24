"""success.py: is the cable management arm really fitted? A function that reads the state of the simulator and answers step by step.

CC0 1.0 (public domain).

The rules are those of the benchmark task "fit-the-cable-management-arm-to-its-rails" (scoring in its task.json): 1, 2/3, 1/3 or 0. "Catch engaged" is measured as the depth
of the catch behind its tooth. Two things are added that a photo hardly shows, marked OURS below: the stop bracket's key must have sprung up, the support bar's plunger must be up.

steps(S) needs only world poses: S = {part name: (position in metres, 3x3 rotation matrix)}. It knows nothing about MuJoCo, so it also takes Isaac Lab's body_pos_w and
body_quat_w. Readers: from_mujoco(model, data) and from_usd(stage).

    S = from_mujoco(m, d); for name, r in steps(S).items(): print(name, r["ok"], r["value"], r["need"])
    score(S)                                    the task's tier for this one moment
    T = Trial(); T.add(t, S, hands_mm); ...; T.result()      the whole trial: fell off the bench, hands clear, nothing moving for 1 s
    slide_test(m, d)                            pulls the server out 600 mm and pushes it back: does the arm follow without jamming?
"""
import math
import numpy as np
import cable_arm as ca

# name: (limit, whose, why)
LIMITS = dict(
    front_mm=(3.5, "task", "front of the clip to the stop face. Fully home is 0; the catch drops in below 0.5"),
    side_mm=(2.5, "task", "sideways from the tab's line; more means the wrong tab, or beside it"),
    height_mm=(2.0, "task", "above or below the tab's line; more means on top of the tab instead of round it"),
    turn_deg=(3.0, "task", "yaw and tilt of the clip; an arm that is upside down shows 180 degrees of tilt"),
    catch_mm=(1.5, "task, measured our way", "the task says: catch engaged. Here: how deep the catch stands behind the 2.5 mm tooth. A clip that is 1 mm short looks home, but its catch rides on top (0 mm) and a light pull takes it off"),
    rest_mm=(1.5, "task", "gap between the hinge end and the support bar; the arm must lie on the bar, not hang from its clips"),
    under_mm=(1.0, "task", "no more than this below the bar's top: otherwise the hinge end hangs in front of the bar"),
    stop_rad=(0.15, "task", "stop bracket from shut, about 9 degrees"),
    key_mm=(1.0, "OURS", "the stop bracket must have sprung up again to within this. Pressed down, its key is out of the groove and the bracket swings open at a touch, even at 8 degrees"),
    bar_mm=(1.0, "OURS", "free end of the support bar from its stop"),
    plunger_mm=(1.0, "OURS", "plunger below its top position; if it is down, the bar is not locked and the arm's rest swings away"),
    hands_mm=(30.0, "task", "both hands at least this far from the arm and from the stop bracket"),
    still_s=(1.0, "task", "nothing moves for this long"),
    still_mm=(2.0, "task", "what counts as moving, over that time"),
    fell_mm=(10.0, "task", "lowest point of the arm this far below the bench top: it fell off, 0 for the whole trial"),
)
L = {k: v[0] for k, v in LIMITS.items()}
ORIGIN = {b.name: b.origin for b in ca.parts()}                                                  # where each part sits when everything is fitted, mm
ARM = ("inner_basket", "outer_basket", "inner_clip", "outer_clip", "inner_catch", "outer_catch")


def rel(S, part, base):
    """Pose of a part as seen from another part, in mm, in the fitted frame: a part that is fitted gives its own ORIGIN and no turn."""
    (p, R), (q, Q) = S[part], S[base]; return Q.T@(np.asarray(p) - np.asarray(q))*1e3 + ORIGIN[base], Q.T@R


def point(S, part, base, xyz):
    """A point of a part, given where it is when everything is fitted (mm), seen from another part."""
    p, R = rel(S, part, base); return p + R@(np.asarray(xyz, float) - ORIGIN[part])


def clip_state(S, side):
    """One clip against its own tab. Its front must stand at the stop face, square to it, with the catch down behind the tooth."""
    stop, y = (ca.INNER_STOP, ca.INNER_Y) if side == "inner" else (ca.OUTER_STOP, ca.OUTER_Y); base = "server" if side == "inner" else "rack"; clip = side + "_clip"
    f = point(S, clip, base, (stop, y, ca.TAB_TOP)) - (stop, y, ca.TAB_TOP); R = rel(S, clip, base)[1]
    tip = point(S, side + "_catch", base, (stop + ca.CATCH_FACE, y, ca.TAB_TOP + ca.CATCH_LOW)); behind = tip[0] >= stop - ca.TOOTH_BACK - 0.1
    v = dict(front_mm=-f[0], side_mm=abs(f[1]), height_mm=abs(f[2]), turn_deg=max(math.degrees(abs(math.atan2(R[1, 0], R[0, 0]))), math.degrees(math.acos(np.clip(R[2, 2], -1, 1)))),
             catch_mm=float(np.clip(ca.TAB_TOP + ca.TOOTH_H - tip[2], 0, ca.TOOTH_H)) if behind else 0.0)
    bad = [k for k in ("front_mm", "side_mm", "height_mm", "turn_deg") if v[k] > L[k]] + (["catch_mm"] if v["catch_mm"] < L["catch_mm"] else []) + (["front_mm"] if v["front_mm"] < -1 else [])
    return v, bad


def rest_state(S):
    """Heights of both baskets' undersides at their hinge ends over the bar's top, mm, and whether the arm lies on the bar: right way up, both heights within the limits, and at least 10 mm of one basket's width over the bar or its foot.
    (With both clips on, their play still lets the folded hinge end sit several mm further in: the inner basket is then beside the bar and the outer one carries the arm.)"""
    H, on = [], []
    for b, x0 in (("inner_basket", 392.0), ("outer_basket", 342.0)):
        P = [point(S, b, "bar", (x0 + x, ca.END_Y + 4, ca.LEVEL)) for x in (4, 22.5, 41)]; H.append(P[1][2] - ca.BAR_TOP); on.append(min(P[2][0], ca.BAR_X[1]) - max(P[0][0], 328.0) >= 10 and -224.5 <= P[1][1] <= 212)
    return H, rel(S, "inner_basket", "bar")[1][2, 2] > 0 and any(on) and -L["under_mm"] <= min(H) and max(H) <= L["rest_mm"]


def steps(S):
    """Every step of the task: ok, the measured value, what is needed, and whose rule it is."""
    r = {}
    for side in ("inner", "outer"):
        v, bad = clip_state(S, side); r[side + "_clip"] = dict(ok=not bad, value={k: round(float(x), 2) for k, x in v.items()}, fails=bad, need="front <= 3.5, sideways <= 2.5, height <= 2 mm, turned <= 3 deg; catch >= 1.5 mm behind the tooth")
    H, ok = rest_state(S); r["on_bar"] = dict(ok=bool(ok), value=[round(float(h), 2) for h in H], fails=[] if ok else ["rest_mm"], need="both hinge ends -1 to 1.5 mm over the bar")
    R = rel(S, "stop_bracket", "bar")[1]; a = abs(math.atan2(R[1, 0], R[0, 0])); r["stop_shut"] = dict(ok=a <= L["stop_rad"], value=round(a, 3), fails=[] if a <= L["stop_rad"] else ["stop_rad"], need="<= 0.15 rad from shut")
    k = ORIGIN["stop_bracket"][2] - rel(S, "stop_bracket", "bar")[0][2]; r["stop_locked"] = dict(ok=bool(k <= L["key_mm"] and r["stop_shut"]["ok"]), value=round(float(k), 2), fails=[] if k <= L["key_mm"] else ["key_mm"], need="sprung up to within 1 mm")
    e = ca.BAR_X[1] - point(S, "bar", "rack", (ca.BAR_X[1], -220, ca.BAR_TOP))[0]; q = ORIGIN["plunger"][2] - rel(S, "plunger", "rack")[0][2]; bad = (["bar_mm"] if abs(e) > L["bar_mm"] else []) + (["plunger_mm"] if q > L["plunger_mm"] else [])
    r["bar_locked"] = dict(ok=not bad, value=dict(bar_mm=round(float(e), 2), plunger_mm=round(float(q), 2)), fails=bad, need="end <= 1 mm from its stop, plunger <= 1 mm down")
    return r


def score(S, ours=True):
    """The task's tier for one moment: 1, 2/3, 1/3 or 0. A bar that is not locked counts as no bar (1/3), a stop bracket that is not locked as open (2/3). ours=False leaves these two out."""
    r = steps(S); clips = r["inner_clip"]["ok"] + r["outer_clip"]["ok"]; bar = r["bar_locked"]["ok"] or not ours; stop = r["stop_shut"]["ok"] and (r["stop_locked"]["ok"] or not ours)
    if clips == 2 and r["on_bar"]["ok"] and bar: return 1.0 if stop else 2/3
    return 1/3 if clips else 0.0


def why(S): return "; ".join(f"{n} ({', '.join(v['fails'])})" for n, v in steps(S).items() if v["fails"]) or "nothing"


class Trial:
    """Follows a whole trial. add() is called as often as you like (20 times a second is enough); the tier must stand, with the hands clear and nothing moving, for one second."""
    POINTS = [("inner_basket", (414, -195, 60)), ("inner_basket", (414, 170, 60)), ("outer_basket", (364, 196, 60)), ("inner_clip", (437, 188, 90)), ("outer_clip", (387, 218, 90)), ("stop_bracket", (336, -180, 78)), ("bar", (405, -200, 57))]
    LOW = [(b, (x, y, z)) for b, X, Y in (("inner_basket", (392, 437), (-199, 173)), ("outer_basket", (342, 387), (-199, 200))) for x in X for y in Y for z in (60, 100)]

    def __init__(s, ours=True): s.fell, s.log, s.ours = False, [], ours

    def add(s, t, S, hands_mm=float("inf")):
        if min(point(S, b, "rack", q)[2] for b, q in s.LOW) < -L["fell_mm"]: s.fell = True
        s.log.append((t, score(S, s.ours), hands_mm, np.array([point(S, b, "rack", q) for b, q in s.POINTS]))); s.log = [e for e in s.log if e[0] >= t - 2.0]

    def result(s):
        """(score, reason)"""
        if s.fell: return 0.0, "the arm fell off the bench"
        t1 = s.log[-1][0]; w = [e for e in s.log if e[0] >= t1 - L["still_s"] - 1e-6]
        if t1 - w[0][0] < L["still_s"] - 0.06: return 0.0, "watched for less than 1 s"
        if min(e[2] for e in w) < L["hands_mm"]: return 0.0, f"a hand is {max(0.0, min(e[2] for e in w)):.0f} mm away, 30 needed"
        P = np.array([e[3] for e in w]); move = np.linalg.norm(P - P[-1], axis=2).max()
        if move > L["still_mm"]: return 0.0, f"something still moves, {move:.1f} mm in the last second"
        return min(e[1] for e in w), "held for 1 s, hands clear, nothing moving"


def from_mujoco(m, d): return {n: (d.body(n).xpos.copy(), d.body(n).xmat.reshape(3, 3).copy()) for n in ORIGIN}


def hands_gap(m, d, prefix="hand"):
    """Smallest distance in mm between any shape whose name starts with prefix and the arm or the stop bracket."""
    import mujoco as mj
    solid = [i for i in range(m.ngeom) if m.geom_contype[i]]; A = [i for i in solid if m.body(m.geom_bodyid[i]).name in ARM + ("stop_bracket",)]; H = [i for i in solid if m.geom(i).name.startswith(prefix)]; best = 1.0; f = np.zeros(6)
    for h in H:
        for a in A:
            if np.linalg.norm(d.geom_xpos[h] - d.geom_xpos[a]) - m.geom_rbound[h] - m.geom_rbound[a] < min(best, 0.1): best = min(best, mj.mj_geomDistance(m, d, h, a, 0.1, f))
    return best*1e3 if H else float("inf")


def from_usd(stage):
    """The same poses from a USD stage (Isaac Sim), at its current state. Parts are found by name, wherever the file was referenced in."""
    from pxr import UsdGeom
    c = UsdGeom.XformCache(); S = {}
    for prim in stage.Traverse():
        if prim.GetName() in ORIGIN and prim.GetName() not in S and prim.HasAPI("PhysicsRigidBodyAPI"): M = np.array(c.GetLocalToWorldTransform(prim)); S[prim.GetName()] = (M[3, :3], M[:3, :3].T)
    return S


def slide_test(m, d, out_mm=600.0, seconds=3.0, limit_N=60.0, log=None):
    """Opens the server's front latches and slides it out and back on a copy of the state, with a hand that pulls and pushes with at most limit_N. The arm must follow, both clips stay on, no hinge reaches its stop,
    no parts overlap by more than 0.5 mm, and in the end everything still counts as fitted. Returns ok, the reasons if not, and the numbers."""
    import mujoco as mj
    e = mj.MjData(m); e.qpos[:] = d.qpos; e.ctrl[:] = d.ctrl; e.eq_active[:] = d.eq_active; e.eq_active[m.equality("front_latches").id] = 0; mj.mj_forward(m, e); j = m.joint("server"); qa, va = j.qposadr[0], j.dofadr[0]; dt = m.opt.timestep; T = seconds; A = out_mm/2e3; far = 0.0; peak = [0.0, 0.0]; deep = 0.0; F = 0.0; bad = []; lost = None
    J = [m.joint(n) for n in ("outer_basket", "inner_clip", "outer_clip")]; room = 1e9; before = score(from_mujoco(m, e))
    for i in range(int((2*T + 0.8)/dt)):
        t = i*dt; u = min(t, T) if t < T + 0.3 else min(t - 0.3, 2*T); w = A*(1 - math.cos(math.pi*u/T)); v = A*math.pi/T*math.sin(math.pi*u/T)*(u < 2*T)
        f = float(np.clip(6000*(w - e.qpos[qa]) - 250*(e.qvel[va] - v), -limit_N, limit_N)); e.qfrc_applied[va] = f; mj.mj_step(m, e); F += 0.01*(f - F)                 # read through a 20 ms filter, as a gauge would
        if i % 25: continue
        x = e.qpos[qa]*1e3; far = max(far, x); peak = [max(peak[0], F), min(peak[1], F)]; deep = min(deep, float(e.contact.dist[:e.ncon].min())*1e3 if e.ncon else 0)
        for q in J:
            if q.name != "outer_basket" or x > 30: room = min(room, e.qpos[q.qposadr[0]] - q.range[0], q.range[1] - e.qpos[q.qposadr[0]])                                   # folded, the baskets lie side by side: that is the elbow's natural end
        if log is not None: log.append((t, x, F))
        if i % 500 == 0 and lost is None and (S := from_mujoco(m, e)) and (clip_state(S, "inner")[1] or clip_state(S, "outer")[1]): lost = x
    S = from_mujoco(m, e); back = e.qpos[qa]*1e3
    if far < out_mm - 5: bad.append(f"stuck at {far:.0f} mm on the way out")
    if back > 3: bad.append(f"stuck {back:.0f} mm before home on the way back")
    if lost is not None: bad.append(f"a clip was off its tab at {lost:.0f} mm")
    if deep < -0.5: bad.append(f"parts overlap by {-deep:.2f} mm")
    if room <= 0.01: bad.append("a hinge reached its stop")
    if score(S) < 1: bad.append("not fitted any more: " + why(S))
    return dict(ok=not bad, why=bad, out_mm=round(far, 1), back_mm=round(back, 2), pull_N=round(peak[0], 1), push_N=round(-peak[1], 1), overlap_mm=round(-deep, 3), room_deg=round(math.degrees(room), 1), score_before=before, score_after=score(S))
