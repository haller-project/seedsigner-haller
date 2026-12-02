"""
    Assignment of the output channels of the word detector, read from the
    weights manifest (native.WEIGHTS_MANIFEST, key `detector_channels`):
    role -> channel index. Without the key, the channels of Haller-1.

    Haller-1: 0 word kernel (fingerprint, labels and other text included),
    1 number, 2 card area, 3-6 card corners (unused), 7 height, 8 card kernel,
    9 link, 10 cut or hidden word (unused).

    Reassigned detector: 0 word of the seed
    only, 3 fingerprint line (whole line, prefix included), 4 check code line,
    5 text outside the list (handwritten or printed), 6 crossed-out word, 7
    height (also of the lines of channels 3 to 5), 10 cut or hidden word; 1,
    2, 8, 9 as in Haller-1.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, fields
from typing import Optional

from .native import WEIGHTS_MANIFEST

MANIFEST_KEY = "detector_channels"
# factor applied to the height map (channel 7) of the detector, measured once per detector on the simulated validation
# set; 1 without the key
HEIGHT_FACTOR_KEY = "detector_height_factor"



@dataclass(frozen=True)
class Channels:
    """ Channel index of each output of the detector; None for an output it does not give. """
    word: int = 0
    number: int = 1
    card: int = 2
    height: int = 7
    card_kernel: int = 8
    link: int = 9
    fingerprint: Optional[int] = None
    code: Optional[int] = None
    other_text: Optional[int] = None
    crossed_out: Optional[int] = None
    cut: Optional[int] = None

    @property
    def reassigned(self) -> bool:
        """ True if the detector gives the fingerprint line in a channel of its own. """
        return self.fingerprint is not None


HALLER_1 = Channels()



def read_channels(detector_path: str) -> Channels:
    """
        Channels of the detector `detector_path`, from the manifest in its
        directory; HALLER_1 if the manifest has no MANIFEST_KEY. Raises
        ValueError for an unknown role or a channel out of 0-10.
    """
    path = os.path.join(os.path.dirname(os.path.abspath(detector_path)), WEIGHTS_MANIFEST)
    try:
        with open(path) as f:
            assignment = json.load(f).get(MANIFEST_KEY)
    except (OSError, ValueError):
        return HALLER_1
    if not assignment:
        return HALLER_1
    known = {f.name for f in fields(Channels)}
    unknown = set(assignment) - known
    if unknown:
        raise ValueError(f"{path}: unknown detector channels {sorted(unknown)}")
    if any(not isinstance(v, int) or not 0 <= v <= 10 for v in assignment.values()):
        raise ValueError(f"{path}: detector channels out of 0-10")
    return Channels(**assignment)



def read_height_factor(detector_path: str) -> float:
    """
        Factor of the height map of the detector `detector_path`, from the
        manifest in its directory (HEIGHT_FACTOR_KEY); 1.0 without the key.
        Raises ValueError for a value that is not a positive number.
    """
    path = os.path.join(os.path.dirname(os.path.abspath(detector_path)), WEIGHTS_MANIFEST)
    try:
        with open(path) as f:
            factor = json.load(f).get(HEIGHT_FACTOR_KEY, 1.0)
    except (OSError, ValueError):
        return 1.0
    if isinstance(factor, bool) or not isinstance(factor, (int, float)) or not factor > 0:
        raise ValueError(f"{path}: {HEIGHT_FACTOR_KEY} must be a positive number")
    return float(factor)
