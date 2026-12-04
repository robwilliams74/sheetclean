"""sheetclean: flag likely sheet switches on a traced surface and crop the clean regions.

A surface (tifxyz grid) is compared against a surface prediction volume. Where
the surface's normal disagrees with the sheet direction in the prediction, the
surface is probably crossing from one sheet to another. Low-disagreement regions
are written out as tifxyz patches.
"""
__version__ = "0.1.0"
