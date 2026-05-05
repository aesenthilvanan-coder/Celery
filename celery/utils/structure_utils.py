"""Secondary-structure string helpers when experimental DSSP is not available."""

from __future__ import annotations


def coil_annotation_when_unknown(length: int) -> str:
    """
    Return 'C' (coil) for every position.

    This explicitly means secondary structure was not determined; it is not a
    predicted fold from sequence.
    """
    return "C" * length
