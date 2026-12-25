# The YCB mug and bowl, really hollow, for contacts that you read out

Collision shapes for the YCB mug (025) and bowl (024) in MuJoCo and OpenUSD. A simulated fingertip touches them where the real wall is, inside, outside, on the rim and in the handle, to about half a millimetre. Good for everything that reads the contacts themselves at zero margin: contact references, grasp labels, touch rewards.

![Mug and bowl cut open, every collision shape in its own color, and a chart of wrong contacts](ycb_hollow.png)

```bash
pip install mujoco numpy scipy
python -m mujoco.viewer --mjcf=mug.xml      # key 3 shows the collision shapes, key 2 hides the picture
```

`mug.xml` and `bowl.xml` each hold one body, ready to `<include>`. Origin and axes are those of the public YCB scans, so your poses fit as they are. For DexYCB and YCB-Video poses run `FRAME=dexycb python ycb_hollow.py`.

## Wrong contacts at 1,000 places, mug / bowl

A round fingertip of 16 mm stands 1 mm in front of the true surface (no touch should be reported), then 1 mm deep in it (a touch should be). MuJoCo 4.2.0, margin 0.

| Collision shape | Shapes | Touch reported, but 1 mm away | Touch missed, 1 mm deep | Steps per second, one core |
|---|---|---|---|---|
| one convex hull of the scan | 1 / 1 | 728 / 586 | 0 / 0 | 20,400 / 18,700 |
| CoACD, default, of the scan | 62 / 50 | 440 / 567 | 0 / 0 | 11,100 / 11,800 |
| CoACD, threshold 0.01, of the scan | 956 / 470 | 218 / 497 | 0 / 0 | 6,800 / 9,000 |
| CoACD, default, of our clean mesh | 40 / 55 | 405 / 404 | 0 / 0 | 12,700 / 11,800 |
| MuJoCo sdf, default, of the scan | 1 / 1 | 182 / 0 | 67 / 558 | 2,900 / 3,800 |
| MuJoCo sdf, depth 8, of our clean mesh | 1 / 1 | 0 / 0 | 2 / 30 | 2,400 / 2,600 |
| **these files** | 145 / 167 | **0 / 0** | **0 / 0** | 23,600 / 21,600 |

Half a millimetre away, ours report 8 and 1 touches too many. On average a touch begins 0.2 mm early. "True surface" here is our clean curve. With the public scan itself as the judge, at 1,500 places on the bowl, CoACD's default reports 793 touches that are 1 mm away, these files none. In MuJoCo Warp with 1,024 worlds on an NVIDIA L4: 162,000 / 154,000 steps per second, CoACD 124,000 / 146,000, one hull 138,000 / 133,000. Boxes and capsules are cheap, so many of them cost less than a few hulls with thousands of corners.

**Look at the mug's scan before you decompose it.** Both public meshes of the mug (google_16k and google_64k) have a false wall inside: between 10 and 38 mm above the table it stands 10 to 18.5 mm too far in, all the way round. We measured no real mug, but the scan's volume of about 138 cm³ at the published 118 g would make it lighter than water. So a finger that reaches in there most likely touches something the real mug does not have. We follow the outside and keep the wall as thick as it is above. `python scanfault.py` prints the measurement.

## Tested, all 18 tests pass (`python test_ycb_hollow.py`, two minutes)

| Test | Mug | Bowl |
|---|---|---|
| Collision surface against the true one: mean, worst | 0.22, 0.64 mm | 0.21, 0.49 mm |
| A 20 mm ball dropped in at 8 places rolls to the floor | 8 of 8 | 8 of 8 |
| A gripper with one tip inside and two outside, 12 N, lifts it 100 mm and holds it for 3.5 s | 5 of 5, slips 0.95 mm | 5 of 5, slips 0.49 mm |
| A fingertip pushed on with 10 N at 60 places goes through the wall | 0 | 0 |
| Thickest finger that fits through the handle; hangs on a 10 mm rod for 10 s | 21.5 mm (true 21.4); yes | |

Fewer or more shapes: `python ycb_hollow.py 0.3` (tolerance in mm) gives 228 / 263 shapes, 0.4 gives 170 / 203, 0.5 the files here, 0.7 gives 109 / 105.

## Where the numbers come from, and what is not tested

- Shape: a clean curve fitted to the public scans (0.11 mm off on average, 95 % within 0.34 mm). Mass 118 g and 147 g: [Calli et al. 2015](https://www.eng.yale.edu/grablab/pubs/calli_icar2015.pdf), table I. Centre of mass and inertia: computed from the shape.
- Contact settings (step 1/120 s, elliptic cone, impratio 10, condim 4, solref 15 ms, margin 0): table I of the [OATH paper](https://arxiv.org/pdf/2610.14379). Friction 0.6 is our choice.
- We ran no training and no hand model. The table above is about contacts only, so it does not say how much a policy gains.
- No real mug or bowl was measured. The USD files hold the same shapes in the same places (compared to 0.0005 mm); they were not opened in Isaac Sim.

## Files

To run the scripts: `pip install usd-core trimesh manifold3d rtree coacd`. `ycb_hollow.py` writes the four model files, `shape.py` holds the curves, `compare.py` and `decompose.py` make the table (`bash fetch.sh` first, for the scans), `gpu_speed.py` the Warp numbers, `picture.py` the picture. Scripts CC0. The shapes follow the YCB scans, so please name them: YCB object set, Calli et al., CC BY 4.0. Made by [mint.gg](https://mint.gg).
