"""One door:   python make_door.py --width 3048 --height 3048 --mount face            writes rolling_door.usda and rolling_door.xml
Many doors: python make_door.py --table doors.csv --test --out built                every opening in the table: built, tested in MuJoCo, timed; writes built/*.usdc, built/*.xml and table.md
Sizes are the opening in the wall in millimetres, as a scan gives them. --mount face: on the face of the wall; jambs: inside the opening (the clear opening gets smaller, the program says by how much).
--slat curved48 | curved70 | flat67 | auto   --operate push | chain | motor | auto   --open 0..1 (how far open the door starts)   --spring ok | broken   --usdc (binary USD)"""
import argparse, csv, json, os, sys, time, rolling_door as rd


def build(row, out, ending):
    k = {a: row[a] for a in ("mount", "slat", "operate", "spring") if row.get(a)}; t0 = time.perf_counter(); d = rd.Door(float(row["width"]), float(row["height"]), opened=float(row.get("opened") or 0), **k); os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    open(out + ".xml", "w").write(d.mjcf()); t1 = time.perf_counter(); d.usd(out + ending); return d, 1000*(t1 - t0), 1000*(time.perf_counter() - t1)


def table(path, out, test, seeds, ending):
    from concurrent.futures import ProcessPoolExecutor
    from pxr import Usd, UsdPhysics, UsdSemantics, UsdShade      # noqa: F401  loaded before the clock starts
    rows = list(csv.DictReader(open(path))); done = []; build(rows[0], os.path.join(out, "warm"), ending); [os.remove(os.path.join(out, "warm" + e)) for e in (ending, ".xml")]
    for r in rows: d, a, b = build(r, os.path.join(out, r["name"]), ending); done.append((r, d, a, b))
    checks = {}
    if test:
        import test_rolling_door as T
        with ProcessPoolExecutor(3) as p:
            jobs = {(r["name"], s): p.submit(T.check_door, d, s) for r, d, _, _ in done for s in range(seeds)}
            for (n, s), f in jobs.items(): checks.setdefault(n, []).extend(f.result())
    L = ["| Door | Opening, mm | Mounting | Slat | Moved by | Clear opening, mm | Above the lintel, mm | Curtain, kg | Hand force, N | Force on a pallet, N | Built in, ms | Checks |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]; bad = 0
    for r, d, a, b in done:
        c = checks.get(r["name"], []); ok = sum(x[4] for x in c); bad += len(c) - ok; g = lambda s: max((x[1] for x in c if s in x[0]), default=None); f = g("by hand"); p = g("pallet: force"); q = d.facts(); how = {"push": "hand at the bar", "chain": f"hand chain {d.ratio}:1", "motor": "motor"}[d.operate]
        L.append(f'| {r["name"]} | {d.W:.0f} x {d.H:.0f} | {d.mount} | {d.slat} | {how} | {d.w:.0f} x {d.h:.0f} | {q["headroom_mm"] if d.mount == "face" else 0} | {d.cur_kg:.0f} | {"" if f is None else f"{f:.0f}"} | {"" if p is None else f"{p:.0f}"} | {a + b:.0f} | {f"{ok}/{len(c)}" if c else ""} |')
        for x in c:
            if not x[4]: print("FAIL", r["name"], x)
    t = "\n".join(L); print(t); open(os.path.join(out, "table.md"), "w").write(t + "\n"); print(f"{len(done)} doors built in {sum(a + b for _, _, a, b in done)/1000:.2f} s"); return bad == 0


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); p.add_argument("--width", type=float); p.add_argument("--height", type=float); p.add_argument("--mount", default="face"); p.add_argument("--slat", default="auto"); p.add_argument("--operate", default="auto"); p.add_argument("--spring", default="ok")
    p.add_argument("--open", type=float, default=0.0, dest="opened"); p.add_argument("--out"); p.add_argument("--usdc", action="store_true"); p.add_argument("--table"); p.add_argument("--test", action="store_true"); p.add_argument("--seeds", type=int, default=1); a = p.parse_args()
    if a.table: sys.exit(not table(a.table, a.out or "built", a.test, a.seeds, ".usdc"))
    if not (a.width and a.height): p.error("give --width and --height, or --table")
    try: d, x, u = build(vars(a), a.out or "rolling_door", ".usdc" if a.usdc else ".usda")
    except ValueError as e: sys.exit(f"cannot build this door: {e}")
    print(json.dumps(d.facts(), indent=1)); print(f'{a.out or "rolling_door"}: MJCF in {x:.0f} ms, USD in {u:.0f} ms')
    if a.test:
        import test_rolling_door as T
        R = T.check_door(d, 0); [print("PASS" if x[4] else "FAIL", x[0], "|", round(x[1], 2), x[2], "| need", x[3]) for x in R]; sys.exit(not all(x[4] for x in R))
