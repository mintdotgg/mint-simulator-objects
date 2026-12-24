# A bowl and a mug that are really hollow

![Left: a cream bowl and a blue mug. Right: the same two, shown as the coloured collision shapes they are made of](bowl_and_mug.jpg)

MuJoCo collides every mesh as its convex hull, so a bowl made from one mesh is a solid lump. The usual way out is to cut the mesh into convex pieces, and for a thin, curved
wall that takes many pieces and still leaves gaps. Here the wall is not cut but tiled: each tile is a box as thick as the wall, placed so that its error is the same on
both sides of the true surface. Boxes, cylinders and capsules are also the fastest shapes a simulator has.

| | Bowl, 160 mm wide | Mug, 95 mm high |
| --- | --- | --- |
| Collision shapes | 217 boxes, 1 cylinder | 32 boxes, 1 cylinder, 10 capsules for the handle |
| Collision surface against the true one, worst point | 0.51 mm | 0.40 mm |
| The same, on average | 0.16 mm | 0.09 mm |
| Mass | 327 g | 292 g |
| Speed with a ball inside, one core | about 40 times real time | about 150 times real time |

What was tested in MuJoCo 4.2, with a time step of 2 ms:

- Both stand level and still on their foot.
- A marble let go at the rim of the bowl comes to rest on its floor.
- Forty balls stay in the bowl, and forty in the mug.
- The mug hangs on a hook by its handle.

Every value is in [`tests_tableware.json`](tests_tableware.json). The sizes are our own; no product was copied. The mass follows from the volume, as stoneware.

## Use them

```bash
python -m mujoco.viewer --mjcf=bowl/bowl.xml
```

Each folder holds MJCF, URDF, OBJ and GLB. The URDF files have not been tested.

## Make your own

`build.py` writes both objects. Change the numbers at its top: rim, foot, height, wall, and how many tiles. For any other round bowl, cup or pot, change the curve.

```bash
pip install mujoco trimesh lxml scipy networkx mapbox_earcut shapely
python build.py              # writes bowl/ and mug/
python test_tableware.py     # measures them, about a minute
```

Free for anything, including commercial work ([CC0](../../LICENSE)).

**Need other hollow things, with hinges, springs or latches?** [mint.gg/made-to-order](https://mint.gg/made-to-order?ref=github-tableware)
