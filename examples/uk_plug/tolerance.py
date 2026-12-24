"""python tolerance.py: how far off may the hand be? For every size of error at least 100 tries, once with a soft and once with a stiff hand. Writes tolerance.json. A few minutes on 3 cores.

An error is an error in the estimated place of the socket: the whole straight path of the hand is shifted, or turned about the middle of the socket's face, and the plug follows it at 20 to 60 mm/s with at most 80 N.
In each try: another plug and another socket from the range the limits allow, other friction, springs and weight (RANGE in uk_plug.py), and small errors in all other directions, up to 0.2 mm and 0.3 degrees.
A try counts when the plug ends less than 0.5 mm from being in. Soft and stiff hand get the same tries."""
import json, os, sys, time
from multiprocessing import Pool
import numpy as np
import uk_plug as U, hand
from hand import Hand
mm = [0.25, 0.5] + [round(v, 1) for v in np.arange(0.7, 1.81, 0.1)]; soft = [round(v, 2) for v in np.arange(1, 9.01, 0.5)]; stiff = [round(v, 2) for v in np.arange(0.25, 2.51, 0.25)]
AXES = dict(sideways=("y", 0, mm), up=("z", 1, mm), down=("z", -1, mm), tilt_top_first=("pitch", 1, None), tilt_foot_first=("pitch", -1, None), turned_sideways=("yaw", 0, None), roll=("roll", 0, None))
TOGETHER = ((0.5, 1.0), (1.0, 1.0), (1.0, 2.0), (1.0, 3.0), (1.5, 5.0))        # all five errors at once, each drawn from the whole range up to so many mm and degrees
SMALL = dict(y=0.2, z=0.2, roll=0.3, pitch=0.3, yaw=0.3); N = 100; DT = 0.0005


def one(job):
    """One try: the error, the hand, a seed. Returns mm left and the largest force across the way in."""
    ax, size, kind, i = job
    if ax == "together": r = np.random.default_rng([99, i]); err = {k: float(r.uniform(-1, 1))*size[k in ("roll", "pitch", "yaw")] for k in SMALL}
    else: j, sign, _ = AXES[ax]; r = np.random.default_rng([list(AXES).index(ax), i]); err = {k: float(r.uniform(-v, v)) for k, v in SMALL.items()}; err[j] = size*(sign or float(r.choice((-1, 1))))
    s = Hand(kind, dt=DT, err=err, size=U.random_plug(r), holes=U.random_socket(r), **U.random_forces(r)); v = float(r.uniform(20, 60)); f = [0.0, 0.0, 99.0]

    def stuck(s):                                                # the hand has pushed with all its force for 60 ms and nothing moves: no need to go on
        f[0] = max(f[0], s.side()); x = s.d.joint("hand").qpos[0]*1e3
        if s.d.actuator_force[0] > 79 and abs(x - f[2]) < 0.05: f[1] += 0.002
        else: f[1], f[2] = 0.0, x
        return f[1] > 0.06
    s.go(3.0, v, 0.1, every=0.002, until=stuck); return s.left(), f[0]


def main(cores=3, only=None):
    t0 = time.time(); jobs = [(ax, e, kind, i) for ax, (j, _, L) in AXES.items() if not only or ax in only for kind in ("soft", "stiff") for e in (L or (soft if kind == "soft" else stiff)) for i in range(N)]; out = {}
    if not only or "together" in only: jobs += [("together", e, kind, i) for kind in ("soft", "stiff") for e in TOGETHER for i in range(2*N)]
    with Pool(cores) as P:
        for (ax, e, kind, i), (left, side) in zip(jobs, P.imap(one, jobs, chunksize=25)): out.setdefault((ax, kind), {}).setdefault(e, []).append((left, side))
    T, A = {}, {}
    for (ax, kind), L in out.items():
        if ax == "together": A[kind] = {f"{e[0]:g} mm, {e[1]:g} degrees": [round(100*sum(q[0] < w for q in v)/len(v)) for w in (0.5, 2.0)] for e, v in L.items()}; print("all errors at once", kind, A[kind], "% less than 0.5 mm from being in, % less than 2 mm", flush=True); continue
        ok = {e: sum(q[0] < 0.5 for q in v) for e, v in L.items()}; good = [e for e in ok if all(ok[f] >= 0.95*N for f in ok if f <= e)]; far = max(good, default=0.0); u = "mm" if AXES[ax][2] else "degrees"
        T.setdefault(ax, {})[kind] = dict(unit=u, up_to=far, gone_in=ok, within_2_mm={e: sum(q[0] < 2.0 for q in v) for e, v in L.items()}, side_N=round(float(np.median([q[1] for q in L[far]])), 1) if far else None); print(f"{ax:16s} {kind:5s} at least 95 of {N} up to {far:g} {u}, side force there {T[ax][kind]['side_N']} N |", " ".join(f"{e:g}:{n}" for e, n in ok.items()), flush=True)
    json.dump(dict(tries_each=N, step=DT, push_limit_N=80, hands={k: dict(N_per_m=v[0], Nm_per_rad=v[1]) for k, v in hand.HANDS.items()}, small_errors=SMALL, table=T, all_at_once_percent=A), open("tolerance.json" if not only else f"tolerance_{only[0]}.json", "w"), indent=1); print(f"{len(jobs)} tries in {time.time() - t0:.0f} s")


if __name__ == "__main__": main(int(os.environ.get("CORES", 3)), sys.argv[1:] or None)
