"""python test_osfp.py: push in, pull on, take out, measured in MuJoCo against table 9-1 of the OSFP specification Rev 5.0 (insertion at most 40 N, extraction at most 30 N, retention at least 125 N)."""
import json, sys, numpy as np, mujoco as mj, osfp
R = []


def check(n, v, ok, u, need): R.append(dict(test=n, value=round(float(v), 3), unit=u, need=need, ok=bool(ok))); print("PASS" if ok else "FAIL", n, "|", round(float(v), 3), u, "| need", need, flush=True)


class Sim:
    def __init__(s, x=0.0, **k): s.m = mj.MjModel.from_xml_string(osfp.mjcf(x, **k)); s.d = mj.MjData(s.m); mj.mj_forward(s.m, s.d); s.b = s.m.body("module").id; s.t = s.m.body("tab").id
    x = lambda s: s.d.qpos[s.m.joint("module").qposadr[0]]*1000
    flap = lambda s, n: s.d.qpos[s.m.joint("flap_" + n).qposadr[0]]

    def hold(s, y=0.0, yaw=0.0):
        """A hand that keeps the module level and in line, softly sideways (3 N/mm), carries its weight, and leaves X free."""
        q = s.d.qpos[s.m.joint("module").qposadr[0]:][:7]; v = s.d.qvel[s.m.joint("module").dofadr[0]:][:6]; f = np.zeros(6); f[1:3] = 3000*(np.array([y, 0]) - q[1:3]) - 8*v[1:3]; f[2] += 9.81*0.116
        Rm = s.d.xmat[s.b].reshape(3, 3); f[3:] = Rm@(-3.0*2*np.sign(q[3])*(q[4:7] - np.array([0, 0, yaw/2])) - 0.004*v[3:]); s.d.xfrc_applied[s.b] = f

    def lead(s, to, speed=20.0, grip="push", y=0.0, yaw=0.0, rest=0.3, track=None):
        """Moves the module (or the tab) along X to a place in mm. Returns the largest force used."""
        site = s.m.site(grip).id; b = s.b if grip == "push" else s.t; x0 = s.d.site_xpos[site][0]*1000; T = abs(to)/speed; t0 = s.d.time; top = 0.0; last = 0.0
        while s.d.time - t0 < T + rest:
            s.hold(y, yaw); w = x0 + to*min((s.d.time - t0)/T, 1); v = s.d.cvel[b][3]; F = float(np.clip(40*(w - s.d.site_xpos[site][0]*1000) - 60*v*0.4, -160, 160)); s.d.qfrc_applied[:] = 0; q = np.zeros(s.m.nv)
            mj.mj_applyFT(s.m, s.d, np.array([F, 0, 0]), np.zeros(3), s.d.site_xpos[site].copy(), b, q); s.d.qfrc_applied += q; last = 0.98*last + 0.02*F; top = max(top, abs(last)); mj.mj_step(s.m, s.d)       # force read through a 10 ms filter, as a gauge would
            if track is not None: track.append((s.x(), last))
        assert np.isfinite(s.d.qpos).all(); return top

    def pull(s, F, sec=0.6):
        n = int(sec/s.m.opt.timestep); s.d.qfrc_applied[:] = 0
        for k in range(n):
            s.hold(); s.d.xfrc_applied[s.b, 0] = F*min(1, 3*k/n); mj.mj_step(s.m, s.d)
            if s.x() < -12: break                                    # it is out
        return s.x()


s = Sim(-90); T1 = []; f = s.lead(90.6, track=T1, rest=0.5); check("pushed in from outside: it seats", s.x(), abs(s.x()) < 0.15, "mm from the stop", "< 0.15"); check("insertion force", f, f <= 40, "N", "<= 40, table 9-1")
s.pull(0, 0.3); check("both flaps are in their pockets", max(s.flap("l"), s.flap("r"))*osfp.FLEN, max(s.flap("l"), s.flap("r"))*osfp.FLEN < 0.05, "mm from fully in", "< 0.05")
x = s.pull(-125); check("pulled at 125 N on its body: it stays", -x, -x < 0.30, "mm out", "< 0.30, the latch has 0.21 of play"); x = s.pull(-200); check("the same at 200 N", -x, -x < 0.35, "mm out", "< 0.35")
s.pull(0, 0.3); T2 = []; f = s.lead(-95.0, grip="grip", track=T2); check("pulled by its tab: it comes out", s.x(), s.x() < -88, "mm", "< -88"); check("extraction force at the tab", f, f <= 30, "N", "<= 30, table 9-1")
for y in (0.1, -0.1): q = Sim(-90); q.lead(90.6, y=y/1000, rest=0.5); check(f"hand {y} mm off sideways: it still seats", q.x(), abs(q.x()) < 0.15, "mm from the stop", "< 0.15")
q = Sim(-90); q.lead(90.6, yaw=0.0087, rest=0.5); check("hand turned 0.5 degrees: it still seats", q.x(), abs(q.x()) < 0.15, "mm from the stop", "< 0.15")
q = Sim(-90); q.lead(86.0, rest=0.4); q.pull(0, .2); a = q.pull(-20, .4); check("stopped 4 mm short: it is not latched, 20 N takes it out", a, a < -6, "mm", "< -6")
json.dump(dict(mujoco=mj.__version__, specification="OSFP Module Specification Rev 5.0, table 9-1", results=R), open("tests.json", "w"), indent=1); json.dump(dict(push=T1[::10], out=T2[::10]), open("curves.json", "w")); sys.exit(not all(r["ok"] for r in R))
