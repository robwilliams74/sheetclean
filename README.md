# sheetclean

Flags places where a traced scroll surface (a spiral fit or a segment) is probably crossing from one papyrus sheet to another, and writes out the low risk regions as tifxyz patches that a later spiral fit run can take as input.

Status: research prototype, version 0.1.0 (early release).

The full write-up, with figures, every negative result and the data sources, is in [docs/WRITEUP.md](docs/WRITEUP.md).

## How it works

1. For every vertex of the surface grid, cut an 11 voxel cube from a surface prediction volume, and take the dominant direction of its gradient structure tensor (Gaussian sigma 1) as the local sheet normal.
2. Misalignment = 1 - |dot(surface normal, sheet normal)|. A surface that stays on one sheet lines up with it; one that cuts across the sheet stack does not.
3. Smooth the misalignment with a 3 x 3 mean on the grid.
4. Keep cells below a threshold (by default, the lowest 50% of scored cells). Keep 8 connected regions of at least 200 cells, and write each one as a tifxyz patch (-1 outside the region).

## Usage

```
pip install .
sheetclean --surface path/to/surface.tifxyz --prediction path/to/surface_prediction.zarr/0 --out out_dir \
    [--keep 0.5] [--min-region 200] [--rows LO HI] [--z-range LO HI]
```

The surface and the prediction must be in the same voxel frame. The prediction is read block by block, so only the blocks near the surface need to be present locally.

Outputs: `misalignment.tif` (smoothed, -1 where unscored), `regions.tif` (region ids), `patches/clean_NNNN/` (tifxyz) and `summary.json`.

## Evaluation so far (PHercParis4 and PHerc0139)

All numbers are scored only where verified patches (or, for PHerc0139, human segments) exist. The tool tends to keep exactly those well covered regions, so what it removes elsewhere is not scored. Area kept is shown next to every wrong sheet share.

**Spiral fit generation 19 on PHercParis4.** The ground truth is human verified patches: a fit vertex is wrong when it lies a full sheet away from the verified patch it sits over. Design was done on one z slab, and the test ran unchanged on a held out slab.

| Slab | Area kept | Wrong sheet share, uncropped | Wrong sheet share, cropped | Random crop, same area |
|---|---|---|---|---|
| z 9216 to 9792 (design) | 44% | 18.8% | 12.3% | 18.8% |
| z 11520 to 12096 (held out) | 43% | 19.7% | 11.2% | 19.8% |

On the held out slab the cropper removes 57% of wrong sheet vertices and keeps 84% of correct ones. It is a filter, not a fix: about 11% of what it keeps is still on the wrong sheet.

The feature also ranks whole patches. On the held out slab it separates verified patches where the fit strays to another sheet from ones where it does not with AUC 0.84 (patch size alone: 0.62). That holds within quartiles of local sheet density.

**PHerc0139 (a second scroll).** The label is different here: two published per wrap segments of different windings meeting and then separating, rather than a fit straying from verified patches.
- The same feature, unchanged, ranks segment tiles with AUC 0.72.
- **The cropper does not help on this scroll.** At the same 50% level, unchanged, it keeps 46% of the area and the wrong sheet share goes from 15.8% to 17.6%, against 15.8% for a random crop of the same area. The crop gain shown above is therefore validated on one scroll and one fit only.

## Limits

- There is one surface prediction model, and one spiral fit has been evaluated. The cropper's gain did not carry to a second scroll (PHerc0139).
- The scores cover only regions with verified patches or segments.
- The switch line itself is located only coarsely: the detector's peak falls within one grid cell (20 voxels) of the transition in 64% of switched strands on slab B and 67.5% on slab C, against about 50% for a random point.

## Reproducing the evaluation

The scripts in `experiments/` produced every number above and in the write-up. They read the public data from the Vesuvius Challenge open data bucket (s3://vesuvius-challenge-open-data); set `SHEETCLEAN_DATA` to the folder where you keep your local copies. Slab A (z 9216 to 9792) was used for design; slabs B (z 11520 to 12096) and C (z 10368 to 10944) were run unchanged.

## Data, licences and what is not in this repository

This repository holds code, the method and the write-up only. It contains no scan data, no predictions, no segments and no outputs built from them (such as cropped tifxyz patches). The data are used under their own terms: CC BY-NC 4.0 for the volumes and predictions, plus the Vesuvius Challenge Data Agreement, which does not allow the data to be redistributed. See the licence table in [docs/WRITEUP.md](docs/WRITEUP.md#licences-and-terms). Please get the data from the Vesuvius Challenge yourself, under those terms.

## Credits

Built entirely on data, models and tools published by the Vesuvius Challenge and its community: the scans, the generation 19 spiral fit, the verified patches, the m7 surface prediction and the villa tooling. Full credits are in the write-up.

## Author's note

I'm not a scroll scientist. I run a small AI consultancy, and I got hooked on the Vesuvius Challenge because it's the best puzzle on the internet. I built this with a team of AI assistants, steering the ideas and checking the results. It does one small job: spot where a traced surface has slipped onto the wrong sheet, and keep the clean parts. I hope it saves someone a few hours.

## Licence

MIT, copyright (c) 2026 Rob Williams. The licence covers the code only, not the data it reads.
