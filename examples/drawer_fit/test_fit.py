"""python test_fit.py: 30 made-up drawers with hidden values are pulled in simulation, the recordings get sensor noise, and fit.py has to find the values.
The hidden drawers are not the fitted model: their dry friction rises by up to 25% near standstill and wanders by 5% along the way. No real drawer was measured."""
import json, math
import numpy as np, mujoco as mj
import drawer, fit
rng = np.random.default_rng(7); FS = 100; NX, NF = 0.0004, 0.25     # a recording at 100 Hz, 0.4 mm and 0.25 N of noise


def pull(p, reach, T, stribeck=0.0, wander=0.0, phase=0.0, noise=True, back=True):
    """A hand, soft like a spring and damper, moves the drawer along a smooth path (out, then half way back). Returns t, x, f."""
    q = dict(p); 
    if stribeck or wander: q["friction"] = 1e-6
    m = mj.MjModel.from_xml_string(drawer.mjcf(q)); d = mj.MjData(m); dt = m.opt.timestep; L = []; prev = 0.0; S = T*(2 if back else 1)
    for k in range(int((S + 0.3)/dt)):
        s = min(d.time/T, 1); w = reach*(10*s**3 - 15*s**4 + 6*s**5)
        if back and d.time > T: s = min((d.time - T)/T, 1); w = reach*(1 - 0.5*(10*s**3 - 15*s**4 + 6*s**5))
        vw = (w - prev)/dt; prev = w; x, v = d.qpos[0], d.qvel[0]; F = 1500*(w - x) + 60*(vw - v); ext = 0.0
        if stribeck or wander: ext = -p["friction"]*(1 + stribeck*math.exp(-(v/0.04)**2))*(1 + wander*math.sin(2*math.pi*x/0.13 + phase))*math.tanh(v/0.002)
        d.qfrc_applied[0] = F + ext
        if k % int(1/FS/dt) == 0: L.append((d.time, x, F))
        mj.mj_step(m, d)
    t, x, f = np.array(L).T
    if noise: x, f = x + rng.normal(0, NX, len(x)), f + rng.normal(0, NF, len(f))
    return t, x, f


out = []; sample = None
for n in range(30):
    p = dict(mass=rng.uniform(2, 12), friction=rng.uniform(1, 12), damping=rng.uniform(2, 30), travel=0.4); kw = dict(stribeck=rng.uniform(0, .25), wander=0.05, phase=rng.uniform(0, 6.28))
    rec = [pull(p, rng.uniform(.30, .38), T, **kw) for T in (0.7, 0.9, 1.4, 2.2, 3.5)]; got, info = fit.fit(rec, travel=0.4)
    t, x, f = pull(p, 0.35, 1.1, noise=False, **kw)                  # a sixth pull that the fit has not seen
    t2, x2, f2 = pull(got, 0.35, 1.1, noise=False); t3, x3, f3 = pull(dict(drawer.P0), 0.35, 1.1, noise=False); mv = np.abs(np.gradient(x, t)) > 0.02
    rms = lambda a: float(np.sqrt(((a - f)[mv]**2).mean())); peak = float(np.abs(f).max())
    out.append(dict(hidden={k: round(v, 2) for k, v in p.items()}, found={k: round(v, 2) for k, v in got.items()}, err={k: abs(got[k]/p[k] - 1) for k in ("mass", "friction", "damping")}, unseen_rms=rms(f2), before_rms=rms(f3), peak=peak))
    if n == 3: sample = dict(t=t.tolist(), x=x.tolist(), f=f.tolist(), f_fit=f2.tolist(), f_before=f3.tolist(), **out[-1]); [np.savetxt(f"example_pull_{i+1}.csv", np.c_[r], delimiter=",", header="t,x,f", comments="", fmt="%.5f") for i, r in enumerate(np.array(r).T for r in rec)]
E = {k: np.array([o["err"][k] for o in out])*100 for k in ("mass", "friction", "damping")}; U = np.array([o["unseen_rms"] for o in out]); B = np.array([o["before_rms"] for o in out]); rel = U/np.array([o["peak"] for o in out])*100
res = dict(drawers=30, error_percent={k: dict(median=round(float(np.median(v)), 1), worst=round(float(v.max()), 1)) for k, v in E.items()}, unseen_pull_force_error_N=dict(median=round(float(np.median(U)), 2), worst=round(float(U.max()), 2)), same_before_fitting_N=dict(median=round(float(np.median(B)), 2), worst=round(float(B.max()), 2)), unseen_error_percent_of_peak=dict(median=round(float(np.median(rel)), 1), worst=round(float(rel.max()), 1)), recording="100 Hz, noise 0.4 mm and 0.25 N, five pulls", mujoco=mj.__version__, real_drawer_measured=False)
json.dump(dict(summary=res, drawers=out), open("tests.json", "w"), indent=1); json.dump(sample, open("sample.json", "w")); print(json.dumps(res, indent=1))
