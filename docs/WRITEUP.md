# Finding sheet switches in spiral fits with a surface prediction

By Rob Williams (GitHub: robwilliams74)

## What this is

A small open tool, `sheetclean`, that scores every vertex of a traced scroll surface for the risk that it has crossed from one papyrus sheet to the next, and writes the low risk regions out as tifxyz patches. It is a first attempt at an idea from the organisers' Winding Constraints page (https://scrollprize.org/open_problems/winding_annotations, checked word for word on the live page on 4 Dec 2026):

> An interesting avenue would be identifying methods to automatically crop "good" regions of the spiral fit, and using these as surface patch inputs to a subsequent run.

It comes with its results and its failures.

All numbers below are scored only where verified patches (on PHercParis4) or published per wrap segments (on PHerc0139) exist.

## How it works

At each vertex, the tool takes an 11 voxel cube from the public surface prediction and finds the local sheet direction from the cube's gradients. It compares that direction with the surface's own normal. A surface that follows one sheet lines up with it, while a surface that cuts from one sheet to another sits at an angle to the sheet stack. The tool smooths this misalignment over neighbouring vertices, keeps the lowest scoring half as connected regions of at least 200 vertices, and writes each region as a tifxyz patch.

## Data

- PHercParis4: the generation 19 spiral fit (in the 9.6 um frame), the human verified patches from the spiral dataset, and the m7 surface prediction. Three z slabs of 576 voxels each: A (z 9216 to 9792) for design, B (z 11520 to 12096) held out, C (z 10368 to 10944) for one pre registered check.
- PHerc0139: 37 published per wrap segments (w023 to w059, one winding each) and its m7 surface prediction, in a 9.362 um frame.
- No hidden text, ink detection or ink labels are involved. All data were read from the public open data bucket (s3://vesuvius-challenge-open-data, anonymous access). No data are redistributed with the tool or this note.

### Licences and terms

| Dataset | Where it lives | Licence or terms stated |
|---|---|---|
| PHercParis4 scan, 2.4 um volume 20260411134726 (the frame of everything below) | PHercParis4/volumes/ | CC BY-NC 4.0 (bucket catalogue entry for this volume) |
| Generation 19 spiral fit, segment 20260926044226 | PHercParis4/segments/ | No licence of its own; the bucket's LICENSE.txt is CC BY-NC 4.0 |
| Verified patches, spiral dataset revision 20261019084150 | PHercParis4/representations/spiral/20260411134726-spiral-dataset-20261019084150/ | Its README's licence section points to https://dl.ash2txt.org/LICENSE.txt |
| m7 surface prediction (model 20260413222639-surface-m7), PHercParis4 L2 and PHerc0139 L0 | */representations/predictions/surfaces/ | No licence of its own; bucket CC BY-NC 4.0 |
| PHerc0139 per wrap segments w023 to w059, and scan volume 20260102150214 | PHerc0139/segments/, PHerc0139/volumes/ | Volume: CC BY-NC 4.0 (catalogue); segments: no licence of their own, so bucket CC BY-NC 4.0 |

Sources for those rows: the bucket's LICENSE.txt and metadata.json (both read on 4 Dec 2026), https://scrollprize.org/data (Licenses and How to Cite sections), https://scrollprize.org/faq, https://dl.ash2txt.org/LICENSE.txt.

Two sets of terms sit on top of the licence. The FAQ says publishing is allowed "with the conditions that are specified in the Data Agreement" (a Google Form, https://forms.gle/HV1J6dJbmCB2z5QL8): cite the datasets used, and publish no revelation of hidden text without written approval. The text at dl.ash2txt.org/LICENSE.txt is agreed "By registering for downloads from the Vesuvius Challenge Data Server and Vesuvius Challenge Discord Server", and adds no redistribution of the data without written approval. The Data Agreement was submitted on 3 Dec 2026, and we are registered for the Data Server. The Discord server has not been joined; the FAQ treats it as the usual place to share progress but does not make it a written requirement. The no redistribution term applies, so no data, and none of the tool's outputs built from the data (such as cropped tifxyz surfaces), are published with this note.

PHercParis4 is Scroll 1. The EduceLab-Scrolls terms cover "Scrolls 1-4 and Fragments 1-6 scanned at DLS before 2025". This work uses the 2026 scan (volume 20260411134726), which the catalogue lists as CC BY-NC 4.0; the 2023 volumes that carry the EduceLab Data License were not used.

## Result 1: ranking patches by switch risk

On PHercParis4 a verified patch counts as "switched" when one continuous stretch of the fit lies on the patch's sheet in some places and a full sheet away in others; it counts as "clean" when the fit stays on the sheet. This label uses positions only. The 95th percentile of misalignment over the fit vertices above a patch then ranks switched against clean patches.

![Fig 1](figures/fig1_ranking.png)

| Test | Switched / clean | AUC, misalignment | AUC, patch size alone |
|---|---|---|---|
| PHercParis4 slab A (design) | 143 / 469 | 0.815 | 0.703 |
| PHercParis4 slab B (held out, same script) | 250 / 702 | 0.842 | 0.624 |
| PHerc0139 (second scroll, different label) | 2,973 / 6,056 tiles | 0.724 | 0.675 |

On PHerc0139 size predicts in reverse (smaller tiles switched more), so its strength is 1 minus 0.325.

The PHerc0139 label is different: it marks a tile where two segments of different windings meet and then separate.

On PHerc0139 the fairer number is the AUC within quartiles of tile size, which runs from 0.58 to 0.73. Misalignment (0.72) beats size alone (0.68) there by only a small margin, so most of the PHerc0139 signal that is not size comes from within the size quartiles, and it is weak in the smallest one (0.58).

On PHercParis4 the result holds within quartiles of patch size and of local sheet density (density measured from the prediction alone). On slab B the AUC within density quartiles runs from 0.80 to 0.90. On PHerc0139 the AUC within density quartiles runs from 0.68 to 0.74.

## Result 2: the clean region cropper, a filter for the spiral fit

At the 50% level the cropper keeps about 44% of the fit's area on PHercParis4.

![Fig 2](figures/fig2_cropper.png)

| Test | Area kept | Wrong sheet share, uncropped | Wrong sheet share, cropped | Random crop, same area |
|---|---|---|---|---|
| PHercParis4 slab A (design) | 44% | 18.8% | 12.3% | 18.8% |
| PHercParis4 slab B (held out) | 43% | 19.7% | 11.2% | 19.8% |
| PHercParis4 slab C: different label, low base rate (2,859 wrong points) | 44% | 0.51% | 0.28% | 0.50% |
| PHerc0139 segments | 46% | 15.8% | 17.6% | 15.8% |

On slab B the cropper removes 57% of wrong sheet vertices and keeps 84% of correct ones. About 11% of what it keeps is still on the wrong sheet.

The cropper keeps correct vertices at almost twice the rate of area on PHercParis4 (84% against 43%). It therefore tends to keep the regions that verified patches cover, and what it removes outside them is not scored.

**On PHerc0139 the cropper does no better than a random crop.** To find out whether PHerc0139's label caused that, a single check was designed, hashed and committed before it ran: the PHerc0139 style label (the surface meeting another winding of itself) on a fresh PHercParis4 slab C. There the cropper still beats random crops by about 8 standard deviations. That check rests on 2,859 wrong points, a base rate of 0.5%, against 15.8% on PHerc0139. Whether the PHerc0139 failure comes from that scroll or from the surface type (per wrap segments there, a spiral fit on PHercParis4) is still open.

## Result 3: locating the switch line is coarse

Inside a switched stretch of the fit, the smoothed misalignment map separates transition cells from cells at least 4 cells away with AUC 0.73 on slab A, 0.78 on slab B and 0.77 on slab C. Slab C is a third slab, never used for localisation before: it was scored once with the detector unchanged, in a check whose design was committed before it ran. The map's single highest point falls within one grid cell (20 voxels) of a transition 64% of the time on slab B, against 48% for a random point, and 67.5% of the time on slab C, against 51% for a random point.

The same check tried three other score maps, chosen on slab A only, and none beat the detector. A score built from the prediction value at the vertex was weak on both slabs (AUC 0.57 on A, 0.62 on C). Transitions are broad: a third of a switched stretch sits near both sheets.

![Fig 3](figures/fig3_localisation.png)

## What did not work

**A gap rule.** A first detector flagged edges whose midpoint falls in the gap between sheets while both ends sit on a sheet. On synthetic switches (part of a verified patch moved onto the neighbouring sheet) it scored a column AUC of 0.975. On 77,706 real switch edges in the generation 19 fit it caught 2.7% at a 0.6% false alarm rate, and the midpoint test alone scored AUC 0.44. Where the fit really switches it cuts across the sheet stack at an angle, and the prediction shows a clear gap on both sides at 98% of those places.

![Fig 4](figures/fig4_gap_rule.png)

**Winding labels from the published ray store.** Absolute winding numbers built from the winding inference crossings (seed winding plus the level counted along each ray) disagree on a single verified sheet. Two different rays that cross the same verified sheet within 20 voxels of each other carry the same label 57.5% of the time; within 80 voxels, 43.8%. A per ray integer offset fitted on verified patches lifted held out purity only from 0.68 to 0.75. Rays seeded on the same winding agree closely near the seed, and disagreement grows with the number of sheets counted.

![Fig 5](figures/fig5_ray_labels.png)

**A sampling mistake, found and fixed.** The first version looked for crossings near sampled patch vertices. tifxyz grids here step 20 voxels, so that missed most rays that pierce a patch and made coverage look about 30 times worse than it is. The fixed version measures each crossing's distance to the patch surface along its normal.

## Limits

- One surface prediction model (m7) throughout, and one spiral fit (generation 19).
- Scores exist only where verified patches or published segments exist.
- The cropper's gain is shown on PHercParis4 only, and fails on PHerc0139 segments.
- How the PHerc0139 segments were made is not recorded in what we read, so "human traced" is not claimed.
- The label definitions on slab A were revised twice for validity before slab B was run; slab B and slab C ran unchanged. The evaluation scripts are in the experiments folder of this repository.

## Using it

```
pip install .
sheetclean --surface fit.tifxyz --prediction surface_prediction.zarr/0 --out out_dir --keep 0.5 --min-region 200
```

The surface and prediction must share a voxel frame. Only the prediction blocks near the surface need to be local. Outputs: a misalignment map, a region map, one tifxyz patch per kept region, and a summary.

## Sources and credits

This work is built entirely on data, models and tools other people made and published.

- **Scans.** The PHercParis4 and PHerc0139 volumes are from Vesuvius Challenge. The data page asks that it be cited as: Giorgio Angelotti, Stephen Parsons, Sean Johnson, Elian Rafael Dal Prà, Johannes Rudolph, Paul Tafforeau, Alessandro Mirone, Paul Henderson, Hendrik Schilling, Forrest McDonald, David Josey, Youssef Nader, C. Seth Parker, W. Brent Seales. Vesuvius Challenge, CT Scans of Herculaneum Papyri. Vesuvius Challenge. (https://scrollprize.org/data, How to Cite)
- **Generation 19 spiral fit.** Made by Sean, named in the fit's own notes as its author ("Notes by the fit's author (Sean)", spiral-fit-FIT_NOTES.md in the segment's folder), in the VC3D spiral workspace. Bucket: s3://vesuvius-challenge-open-data/PHercParis4/segments/20260926044226-spiral-output-generation-19/.
- **Verified patches.** From the Vesuvius Challenge spiral-input dataset for PHercParis4 (https://scrollprize.org/data_datasets, README at https://scrollprize.org/data/datasets/spiral-input-PHercParis4-README.md; original at https://dl.ash2txt.org/datasets/spiral_datasets/PHercParis4/). The README does not name the annotators.
- **m7 surface prediction.** Vesuvius Challenge's nnU-Net surface model 20260413222639-surface-m7 (dataset Dataset100_VesuviusSurface, per the bucket catalogue), and its published predictions for PHercParis4 (L2, threshold 0.2) and PHerc0139 (L0, threshold 0.2). The catalogue does not name who trained it.
- **PHerc0139 segments.** w023 to w059 from s3://vesuvius-challenge-open-data/PHerc0139/segments/. We found no record of who made them.
- **Winding inference store** (used only in the negative result above): from the same spiral-input dataset.
- **Spiral fitting method and tooling:** the ScrollPrize villa repository, https://github.com/ScrollPrize/villa, and the tutorial at https://scrollprize.org/tutorial_spiral.

## Licence

MIT for the sheetclean code. Copyright holder: Rob Williams. The data it reads keep their own licences and terms, listed above. The MIT licence covers the code only: the data, and outputs built from the data such as cropped tifxyz surfaces, are not covered by it and are not redistributed.
