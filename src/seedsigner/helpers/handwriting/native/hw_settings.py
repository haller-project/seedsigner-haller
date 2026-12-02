"""
    Settings of the harness given to the handwriting library (hw_settings of
    native/hw_settings.h): the constants of settings.py and of the other
    modules that the reading in C uses, read from their modules at every call
    (fill), so that a bench that sets one on its module (HW_SET of
    the private benches) changes the reading in C as it changed the Python.

    FIELDS is the single description: the C structure (hw_settings.h, written
    by `python -m seedsigner.helpers.handwriting.native.hw_settings`) and the
    ctypes structure (Settings) are generated from it; a test checks that the
    header is up to date.

    Kinds: "d" double, "i" int (an int setting given a value that is not an
    integer raises), "b" bool (int 0/1), ("d", n) n doubles, ("dv", n) at most
    n doubles and their count (`<name>_count`), ("dm", n, m) at most n rows of
    m doubles and their count.
"""
from __future__ import annotations

import ctypes
import os
import sys

# (module, name, kind); module: a module of the package
FIELDS = [
    # decoding of the maps of the detector
    ("settings", "HEIGHT_SCALE", "d"), ("settings", "MIN_KERNEL_PIXELS", "i"), ("settings", "LINE_KERNEL_PIXELS", "i"),
    ("settings", "COVER_SHARE", "d"), ("settings", "KERNEL_SHRINK", "d"), ("settings", "MIN_CARD_KERNEL", "i"),
    ("settings", "MIN_GROUP_WORDS", "i"), ("settings", "ALL", "i"), ("settings", "MIN_OTHER_WORDS", "i"),
    ("settings", "ZOOM_SHARE", "d"), ("settings", "ZOOM_MARGIN", "d"), ("settings", "CUT_AFTER_GAP", "d"),
    ("settings", "BEYOND_TEXT", "d"),
    # lines and columns
    ("settings", "SAME_LINE", "d"), ("settings", "SAME_WORD", "d"), ("settings", "MIN_HEIGHT_SHARE", "d"),
    ("settings", "COLUMN_GAP", "d"), ("settings", "EDGE_LINES", "d"), ("settings", "MIN_COLUMN_LINES", "i"),
    ("settings", "GRID_WORD_GAP", "d"), ("settings", "MIN_GRID_ROWS_SHARE", "d"), ("settings", "PIECE_GAP", "d"),
    ("settings", "MIN_CUT_LENGTH", "d"), ("settings", "ALIGNMENT", "d"), ("settings", "MIN_WORD_LENGTH", "d"),
    ("settings", "MIN_ROW_WORDS", "i"), ("settings", "MIN_ROW_WORD_LENGTH", "d"), ("settings", "BAND_GAP", "d"),
    ("settings", "ANCHOR_LEFT_OUT_LENGTH", "d"), ("settings", "DOUBLE_LINES_GAP", "d"),
    ("settings", "DOUBLE_LINES_SHARE", "d"),
    # numbers
    ("settings", "MIN_ANCHOR_NUMBERS", "i"), ("settings", "WRITTEN", "d"), ("settings", "SLOT_LENGTH", "d"),
    ("settings", "MIN_DRIFT_WORDS", "i"), ("settings", "MAX_DRIFT", "d"), ("settings", "SLOT_SLACK", "d"),
    ("settings", "NUMBER_WORD_GAP", "d"), ("settings", "LINK_THRESHOLD", "d"), ("settings", "LINK_CHANNEL", "b"),
    ("settings", "NUMBER_GAP", "d"), ("settings", "NUMBER_CROP_MARGINS", ("d", 3)), ("settings", "MAX_NUMBER", "i"),
    ("settings", "NUMBER_TRUST", "d"), ("settings", "MIN_NUMBERS_READ", "i"), ("settings", "ORDER_MARGIN", "d"),
    ("settings", "NUMBER_SURE", "d"), ("settings", "NUMBER_PROBABILITY", "d"), ("settings", "MIN_NUMBER_VOTES", "i"),
    # crops, ink statistics
    ("settings", "CROP_VARIANTS", ("dm", 8, 3)), ("settings", "OFF_SHEET", "d"),
    ("settings", "OFF_SHEET_PERCENTILE", "d"), ("settings", "MAX_HEIGHT_SHARE", "d"), ("settings", "STATS_REDUCE", "i"),
    ("settings", "STATS_MARGIN", "d"), ("settings", "SPECK", "d"), ("settings", "CROSSED_OUT", "d"),
    ("settings", "SMALL_WORD_PROBABILITY", "d"), ("settings", "SMALL_PIXELS", "i"), ("settings", "SMALL_HEIGHT", "d"),
    # ink along the lines
    ("settings", "INK_REACH", "d"), ("settings", "INK_GAP", "d"), ("settings", "INK_BAND", "d"),
    ("settings", "INK_STRIP", "i"), ("settings", "INK_LEVEL", "d"), ("settings", "INK_CONTRAST", "d"),
    ("settings", "INK_RULE", "d"), ("settings", "INK_DARK", "d"), ("settings", "INK_THICK", "d"),
    ("settings", "INK_EDGE", "d"), ("settings", "INK_SHIFT", "d"), ("settings", "INK_ALIGN", "d"),
    ("settings", "INK_MIN_LEAD", "d"), ("settings", "INK_MIN_GROWTH", "d"), ("settings", "INK_MIN_WORD", "d"),
    # fingerprint line
    ("settings", "FINGERPRINT_CROPS", ("dm", 8, 3)), ("settings", "FINGERPRINT_MIN_LENGTH", "d"),
    ("settings", "FINGERPRINT_MAX_LINES", "i"), ("settings", "INK_DIGIT_GAP", "d"), ("settings", "TAIL_GAP", "d"),
    ("settings", "FINGERPRINT_NUMBER_GAP", "d"), ("settings", "MAX_EXTRA_ROW_PIECES", "i"),
    ("settings", "FP_FIT_MIN_SLOPE", "d"), ("settings", "FP_FIT_MAX_SLOPE", "d"), ("settings", "FP_FIT_BAND", "d"),
    ("settings", "FP_FIT_REACH", "d"), ("settings", "FP_FIT_GAP", "d"), ("settings", "FP_FIT_MIN_GROWTH", "d"),
    ("settings", "FP_FIT_MAX_EXTENT", "d"),
    # reading of the words
    ("settings", "CANDIDATES", "i"), ("settings", "MAX_REREADS", "i"), ("settings", "FUSION_FLOOR", "d"),
    ("settings", "TEMPERATURE", "d"), ("settings", "PREFIX_COST", "d"), ("settings", "ABBREVIATED_PAGE_PENALTY", "d"),
    ("settings", "ABBREVIATION_EVIDENCE", "d"), ("settings", "ABBREVIATED_MIN_WORDS", "i"),
    ("settings", "ABBREVIATED_SHARE", "d"),
    # roles of the lines, guards
    ("settings", "FINGERPRINT_LLR", "d"), ("settings", "OTHER_TEXT_PENALTY", "d"),
    ("settings", "LOOSE_FINGERPRINT_LLR", "d"), ("settings", "LABEL_MARGIN", "d"), ("settings", "LABEL_FIT", "d"),
    ("settings", "NO_WORD_FIT", "d"), ("settings", "FINGERPRINT_CANDIDATES", "i"),
    ("settings", "FIRST_SEARCH_CHECKS", "i"), ("settings", "FINGERPRINT_TRIM", "d"),
    ("settings", "MIN_DETECTOR_SEED_PROBABILITY", "d"), ("settings", "LEFT_OUT_SCORE", "d"),
    ("settings", "LEFT_OUT_LENGTH", "d"), ("settings", "DIGIT_WORDS", "i"),
    # trust
    ("settings", "MIN_MEDIUM_SEED_PROBABILITY", "d"), ("settings", "WORD_FIT_LOW", "d"),
    # progress (display only)
    ("settings", "DETECTOR_COST", "d"), ("settings", "NUMBER_COST", "d"), ("settings", "LOAD_COST", "d"),
    ("settings", "WORD_COST", "d"), ("settings", "REREAD_COST", "d"), ("settings", "FINGERPRINT_COST", "d"),
    # decoder
    ("decoder", "SPACE_GRAMMAR", "b"), ("decoder", "ABBREVIATIONS", "b"), ("decoder", "ABBREVIATION_LETTERS", "i"),
    ("decoder", "ABBREVIATION_PENALTY", "d"),
    # fingerprint
    ("fingerprint", "MIN_MATCH_PROBABILITY", "d"), ("fingerprint", "SHIFTS", "b"), ("fingerprint", "SHIFT_PRIOR", "d"),
    # check code
    ("checkcode", "CODE_MATCH_PROBABILITY", "d"), ("checkcode", "CODE_LLR", "d"),
    ("checkcode", "CODE_OTHER_TEXT_PENALTY", "d"),
    ("code_lines", "CHECK_CODE", "b"), ("code_lines", "CODE_LINE_STEPS", ("dv", 8)),
    ("code_lines", "CODE_LINE_WIDTH", "d"), ("code_lines", "CODE_MIN_LENGTH", "d"),
    # checksum
    ("checksum", "MIN_SEED_PROBABILITY", "d"), ("checksum", "MIN_PLAUSIBLE_SEED", "d"),
    ("checksum", "MIN_ALTERNATIVE", "d"), ("checksum", "MAX_READINGS", "i"), ("checksum", "BEAM_WIDTH", "i"),
    ("checksum", "MAX_LOG_RATIO", "d"), ("checksum", "MIN_CONFIDENT_WORD", "d"), ("checksum", "COMPENSATED_SUM", "b"),
]

# Settings whose value is a constant of the package rather than a setting (checked equal at every fill)
FIXED = {
    ("settings", "STATUS_RANK"): {"invalid": 0, "uncertain": 1, "valid": 2},
    ("settings", "TRUST_LOW"): 1, ("settings", "TRUST_MEDIUM"): 2, ("settings", "TRUST_HIGH"): 3,
    ("settings", "TRUST_VERIFIED"): 4,
}
# TRUST_RATES (by level 1 to 4) and SEED_LENGTHS (page.py) as arrays
EXTRA = [("settings", "TRUST_RATES", ("d", 5)), ("page", "SEED_LENGTHS", ("dv", 8))]

ALL_FIELDS = FIELDS + EXTRA



def c_name(name: str) -> str:
    return name.lower()



def _ctypes_fields():
    out = []
    for _, name, kind in ALL_FIELDS:
        n = c_name(name)
        if kind == "d":
            out.append((n, ctypes.c_double))
        elif kind in ("i", "b"):
            out.append((n, ctypes.c_int))
        elif kind[0] == "d":
            out.append((n, ctypes.c_double * kind[1]))
        elif kind[0] == "dv":
            out += [(n, ctypes.c_double * kind[1]), (n + "_count", ctypes.c_int)]
        elif kind[0] == "dm":
            out += [(n, (ctypes.c_double * kind[2]) * kind[1]), (n + "_count", ctypes.c_int)]
        else:
            raise ValueError(kind)
    return out



class Settings(ctypes.Structure):
    _fields_ = _ctypes_fields()



def header() -> str:
    """ Text of hw_settings.h. """
    lines = ["/*", " * Settings of the harness read by the handwriting library (generated from native/hw_settings.py:",
             " * do not edit; python -m seedsigner.helpers.handwriting.native.hw_settings writes it).", " */",
             "#ifndef HW_SETTINGS_H", "#define HW_SETTINGS_H", "", "typedef struct {"]
    for module, name, kind in ALL_FIELDS:
        n = c_name(name)
        if kind == "d":
            lines.append(f"    double {n};  /* {module}.{name} */")
        elif kind in ("i", "b"):
            lines.append(f"    int {n};  /* {module}.{name} */")
        elif kind[0] == "d":
            lines.append(f"    double {n}[{kind[1]}];  /* {module}.{name} */")
        elif kind[0] == "dv":
            lines.append(f"    double {n}[{kind[1]}];  /* {module}.{name} */")
            lines.append(f"    int {n}_count;")
        else:
            lines.append(f"    double {n}[{kind[1]}][{kind[2]}];  /* {module}.{name} */")
            lines.append(f"    int {n}_count;")
    lines += ["} hw_settings;", "", "/* the settings of the package (hw_settings_default.c) */",
              "extern const hw_settings hw_settings_default;", "", "#endif", ""]
    return "\n".join(lines)



def _module(name: str):
    import importlib
    return importlib.import_module(f"seedsigner.helpers.handwriting.{name}")



def _int(module: str, name: str, v) -> int:
    if isinstance(v, bool) or not float(v).is_integer():
        raise ValueError(f"{module}.{name} = {v!r}: an integer is expected")
    return int(v)



def fill(out: Settings | None = None) -> Settings:
    """ The settings read now from their modules (a bench may have changed them). """
    s = out or Settings()
    for (module, name), value in FIXED.items():
        if getattr(_module(module), name) != value:
            raise ValueError(f"{module}.{name} is a constant of the reading in C: {value!r} expected")
    for module, name, kind in ALL_FIELDS:
        v = getattr(_module(module), name)
        n = c_name(name)
        if name == "TRUST_RATES":
            v = [float(v.get(level, 0.0)) for level in range(5)]
        if kind == "d":
            setattr(s, n, float(v))
        elif kind == "i":
            setattr(s, n, _int(module, name, v))
        elif kind == "b":
            setattr(s, n, int(bool(v)))
        elif kind[0] == "d":
            if len(v) != kind[1]:
                raise ValueError(f"{module}.{name}: {kind[1]} values expected")
            getattr(s, n)[:] = [float(x) for x in v]
        elif kind[0] == "dv":
            if len(v) > kind[1]:
                raise ValueError(f"{module}.{name}: at most {kind[1]} values")
            a = getattr(s, n)
            for i, x in enumerate(v):
                a[i] = float(x)
            setattr(s, n + "_count", len(v))
        else:
            if len(v) > kind[1] or any(len(row) != kind[2] for row in v):
                raise ValueError(f"{module}.{name}: at most {kind[1]} rows of {kind[2]} values")
            a = getattr(s, n)
            for i, row in enumerate(v):
                a[i][:] = [float(x) for x in row]
            setattr(s, n + "_count", len(v))
    return s



HEADER_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hw_settings.h")
DEFAULTS_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hw_settings_default.c")



def defaults() -> str:
    """ Text of hw_settings_default.c: the settings of the package as written in its modules (the reading of
    haller.h uses them; the benches give theirs through haller_bench.h). """
    s = fill()
    lines = ["/*", " * Settings of the harness as written in the modules of the package (generated from native/hw_settings.py:",
             " * do not edit; python -m seedsigner.helpers.handwriting.native.hw_settings writes it).", " */",
             '#include "hw_settings.h"', "", "const hw_settings hw_settings_default = {"]
    for name, kind in _ctypes_fields():
        v = getattr(s, name)
        if kind is ctypes.c_double:
            lines.append(f"    .{name} = {float(v).hex()},")
        elif kind is ctypes.c_int:
            lines.append(f"    .{name} = {int(v)},")
        elif kind._type_ is ctypes.c_double:
            lines.append(f"    .{name} = {{{', '.join(float(x).hex() for x in v)}}},")
        else:
            rows = ", ".join("{" + ", ".join(float(x).hex() for x in row) + "}" for row in v)
            lines.append(f"    .{name} = {{{rows}}},")
    lines += ["};", ""]
    return "\n".join(lines)



if __name__ == "__main__":
    with open(HEADER_PATH, "w") as f:
        f.write(header())
    with open(DEFAULTS_PATH, "w") as f:
        f.write(defaults())
    sys.stdout.write(f"{HEADER_PATH} and {DEFAULTS_PATH} written\n")
