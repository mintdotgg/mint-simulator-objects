"""python fit.py pull1.csv pull2.csv ...: reads recorded pulls of a real drawer and writes lab_drawer_fitted.xml and .urdf that move the same way.
Each file: three columns with a header, t (s), x (m, how far it is open), f (N, the pull along the drawer; pushing is negative). Three pulls or more, some slow, some fast.

What it finds: the moving mass, dry friction, damping and the end of travel. The equation is m*a + friction*sign(v) + damping*v = f.
Noisy positions are never differentiated twice: the equation is multiplied by smooth windows and integrated by parts, so acceleration and speed become x times a window's own derivative.
End of travel is the farthest the drawer went in your files, so pull it to its stop once.
Not covered: slides that pull themselves shut, and friction that changes along the way. The report says how far off the fit is, so you can see when that matters."""
import csv, json, sys
import numpy as np


def load(path):
    r = list(csv.DictReader(open(path))); return tuple(np.array([float(q[k]) for q in r]) for k in ("t", "x", "f"))


def smooth(y, n):
    k = np.hanning(n + 2)[1:-1]; k /= k.sum(); p = np.pad(y, (n//2, n - 1 - n//2), mode="edge"); return np.convolve(p, k, "valid")


def speed(t, x, width=0.06):
    n = max(3, int(round(width/np.median(np.diff(t)))) | 1); return np.gradient(smooth(x, n), t)


def rows(t, x, f, travel, width=0.24, still=0.02):
    """One equation per window: columns mass, friction, damping. Only windows in which the drawer moves one way and is away from both ends."""
    v = speed(t, x); A, y = [], []; n = int(round(width/np.median(np.diff(t))))
    for a in range(0, len(t) - n, max(1, n//4)):
        i = slice(a, a + n + 1); L = t[i][-1] - t[i][0]; u = (t[i] - t[i][0])/L
        if np.abs(v[i]).min() < still or len(set(np.sign(v[i]))) > 1 or x[i].min() < 0.004 or x[i].max() > travel - 0.006: continue
        w = (u*(1 - u))**3; w1 = 3*(u*(1 - u))**2*(1 - 2*u)/L; w2 = (6*u*(1 - u)*(1 - 2*u)**2 - 6*(u*(1 - u))**2)/L**2; I = lambda q: np.trapezoid(q, t[i]); xx = x[i] - x[i].mean(); c = I(w)
        A.append([I(w2*xx)/c, np.sign(v[i][0]), -I(w1*xx)/c]); y.append(I(w*f[i])/c)
    return np.array(A).reshape(-1, 3), np.array(y)


def solve(A, y):
    from scipy.optimize import lsq_linear
    s = np.abs(A).mean(0); r = lsq_linear(A/s, y, bounds=(0, np.inf)); return r.x/s


def fit(pulls, travel=None):
    travel = travel or float(max(np.percentile(smooth(x, 9), 99.8) for _, x, _ in pulls)); R = [rows(*p, travel) for p in pulls]; R = [r for r in R if len(r[1])]
    if len(R) < 3 or sum(len(r[1]) for r in R) < 25: raise SystemExit("Not enough movement in these files: record three pulls or more, each at least 20 cm, some slow and some fast.")
    A, y = np.vstack([r[0] for r in R]), np.concatenate([r[1] for r in R]); th = solve(A, y); rng = np.random.default_rng(0); B = []
    for _ in range(200):                                              # the spread: the same fit on pulls drawn again at random
        k = rng.integers(0, len(R), len(R)); B.append(solve(np.vstack([R[i][0] for i in k]), np.concatenate([R[i][1] for i in k])))
    lo, hi = np.percentile(B, [5, 95], axis=0); e = y - A@th
    return dict(mass=th[0], friction=th[1], damping=th[2], travel=travel), dict(range90={k: [round(float(a), 3), round(float(b), 3)] for k, a, b in zip(("mass", "friction", "damping"), lo, hi)}, force_error_N=round(float(np.sqrt((e**2).mean())), 3), windows=len(y), pulls=len(R))


if __name__ == "__main__":
    import drawer
    p, q = fit([load(a) for a in sys.argv[1:]]); drawer.write(p, "lab_drawer_fitted")
    print(json.dumps(dict(fitted={k: round(v, 4) for k, v in p.items()}, **q), indent=1))
