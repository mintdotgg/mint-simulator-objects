"""python test_hatch.py: what the hatch does under load, in MuJoCo. Writes tests.json; exits 1 if a check fails."""
import json, math, sys, numpy as np, mujoco as mj, hatch
R = []; D = math.degrees


def check(n, v, ok, u): R.append(dict(test=n, value=round(float(v), 3), unit=u, ok=bool(ok))); print("PASS" if ok else "FAIL", n, "|", round(float(v), 3), u, flush=True)


class Sim:
    def __init__(s, **k): s.m = mj.MjModel.from_xml_string(hatch.mjcf(**k)); s.d = mj.MjData(s.m); s.h, s.w = [s.m.joint(n) for n in ("hinge", "wheel")]; s.g = s.m.site("grip").id; s.b = s.m.body("lid").id
    q = lambda s, j: s.d.qpos[j.qposadr[0]]; v = lambda s, j: s.d.qvel[j.dofadr[0]]

    def go(s, sec, lift=0.0, wheel=None, lid=None):
        """lift: a pull at the grip, always square to the lid. wheel, lid: angles a hand leads them to. Returns the largest grip force and wheel torque used."""
        F = T = 0.0; t0 = s.d.time; w0, h0 = s.q(s.w), s.q(s.h)
        while s.d.time - t0 < sec:
            u = min((s.d.time - t0)/(sec*0.8), 1); u = u*u*(3 - 2*u); s.d.qfrc_applied[:] = 0; f = lift
            if lid is not None: f = 4000*(h0 + (lid - h0)*u - s.q(s.h)) - 300*s.v(s.h)
            if wheel is not None: t = float(np.clip(200*(w0 + (wheel - w0)*u - s.q(s.w)) - 5*s.v(s.w), -60, 60)); s.d.qfrc_applied[s.w.dofadr[0]] += t; T = max(T, abs(t))
            if f:
                n = -s.d.xmat[s.b].reshape(3, 3)[:, 2]*-1; q = np.zeros(s.m.nv); mj.mj_applyFT(s.m, s.d, f*n, np.zeros(3), s.d.site_xpos[s.g].copy(), s.b, q); s.d.qfrc_applied += q; F = max(F, abs(f))
            mj.mj_step(s.m, s.d); assert np.isfinite(s.d.qpos).all()
        return F, T


s = Sim(); s.go(1); check("at rest the lid is shut", D(s.q(s.h)), abs(D(s.q(s.h))) < 0.1, "deg")
s.go(1.5, lift=600); check("dogs in, 600 N at the grip: stays shut", D(s.q(s.h)), D(s.q(s.h)) < 0.3, "deg")
s = Sim(); _, T = s.go(2.5, wheel=hatch.TURN); check("the wheel turns 120 degrees and pulls the dogs in", D(s.q(s.w)), D(s.q(s.w)) > 118, "deg"); R.append(dict(measured="torque to turn the wheel", value=round(T, 2), unit="N m")); print("MEASURED wheel torque", round(T, 2), "N m")
s.go(1); check("unlocked, the lid does not rise by itself", D(s.q(s.h)), D(s.q(s.h)) < 0.2, "deg")
F, _ = s.go(5, lid=1.70); check("the lid opens", D(s.q(s.h)), D(s.q(s.h)) > 95, "deg"); R.append(dict(measured="largest grip force while opening in 4 s", value=round(F, 1), unit="N")); print("MEASURED grip force", round(F, 1), "N")
s.go(3); check("let go, it stays open", D(s.q(s.h)), D(s.q(s.h)) > 95, "deg")
s.go(5, lid=0.0); s.go(2.5, wheel=0.0); check("it closes and the wheel locks it again", D(s.q(s.w)), D(s.q(s.w)) < 2 and D(s.q(s.h)) < 0.3, "deg on the wheel"); s.go(1.5, lift=600); check("locked again: 600 N does not open it", D(s.q(s.h)), D(s.q(s.h)) < 0.3, "deg")
curve = []                                                           # the force a balancing robot has to give, along the way, at standstill
s = Sim(); s.go(2.5, wheel=hatch.TURN)
for a in range(0, 91, 10):
    m, d = s.m, mj.MjData(s.m); d.qpos[:] = s.d.qpos; d.qpos[s.h.qposadr[0]] = math.radians(a); d.qvel[:] = 0; mj.mj_forward(m, d); i = s.h.dofadr[0]; tau = d.qfrc_bias[i] - d.qfrc_passive[i]; curve.append((a, round(float(tau)/0.655, 1)))
R.append(dict(measured="upward force at the grip at standstill, without friction, by lid angle", value=curve, unit="deg, N")); print("CURVE", curve)
F2, _ = (lambda q: (q.go(2.5, wheel=hatch.TURN), q.go(5, lid=1.70))[1])(Sim(spring=0.0)); R.append(dict(measured="the same with a broken counterbalance (spring=0)", value=round(F2, 1), unit="N")); print("MEASURED grip force without spring", round(F2, 1), "N")
json.dump(dict(mujoco=mj.__version__, results=R), open("tests.json", "w"), indent=1); sys.exit(not all(r.get("ok", True) for r in R))
