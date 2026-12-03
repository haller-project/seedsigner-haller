"""The reading calls no function of the C math library whose last bits depend on the platform (exp, log, their float
variants and the like): only the functions of hw_math.h, so that a photo gives the same bits on the PC, the Raspberry
Pi and the ESP32-P4 (newlib). Found on the ESP32-P4: expf and logf in the log-softmax of the reader and log in the
fingerprint lattice gave other last bits to the likelihoods of the candidates of a word, on 28 of 119 pages."""
import os
import re

NATIVE = os.path.join(os.path.dirname(__file__), "..", "src", "seedsigner", "helpers", "handwriting", "native")
# the files that implement the functions of hw_math.h
OWN = {"hw_math.c", "hw_exp.c", "hw_log.c", "hw_hypot.c", "hw_atan2.c", "hw_sin.c", "hw_cos.c"}
LIBM = r"(?<![\w.])(exp|expf|exp2|exp2f|expm1|expm1f|log|logf|log2|log2f|log10|log10f|log1p|log1pf|pow|powf|" \
       r"sin|sinf|cos|cosf|tan|tanf|asin|asinf|acos|acosf|atan|atanf|atan2|atan2f|sinh|cosh|tanh|tanhf|cbrt|cbrtf|" \
       r"hypot|hypotf|erf|erff|lgamma|tgamma)\s*\("


def strip_comments(text: str) -> str:
    text = re.sub(r"/\*.*?\*/", " ", text, flags=re.S)
    return re.sub(r"//[^\n]*", " ", text)


def test_no_platform_dependent_math_call():
    found = []
    for name in sorted(os.listdir(NATIVE)):
        if not name.endswith((".c", ".h")) or name in OWN:
            continue
        code = strip_comments(open(os.path.join(NATIVE, name), encoding="utf-8").read())
        for m in re.finditer(LIBM, code):
            found.append(f"{name}:{code[:m.start()].count(chr(10)) + 1}: {m.group(1)}")
    assert not found, found
