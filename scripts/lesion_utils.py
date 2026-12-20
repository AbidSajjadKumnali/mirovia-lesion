"""Small helpers for fastMRI+ boxes (Paper 2)."""
from __future__ import annotations

IMG = 320  # fastMRI knee reconstructions are 320 x 320


def box_rows(y: int, height: int, img: int = IMG) -> tuple[int, int]:
    """Row range [r0, r1) of a fastMRI+ box in fastMRI's image orientation.

    The fastMRI+ labels were drawn on DICOM-converted images flipped up/down, so a box that
    starts at row y with this height covers rows img - y - height ... img - y here.
    """
    r0 = max(0, img - int(y) - int(height))
    return r0, min(img, r0 + int(height))


def box_slices(x: int, y: int, width: int, height: int, img: int = IMG) -> tuple[slice, slice]:
    """(row slice, column slice) of a box, for indexing an image as image[rows, cols]."""
    r0, r1 = box_rows(y, height, img)
    c0 = max(0, int(x))
    return slice(r0, r1), slice(c0, min(img, c0 + int(width)))
