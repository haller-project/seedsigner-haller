"""The vector path of the engine on the ESP32-P4: a barrier between a vector store and the scalar loads that follow it.

On the ESP32-P4 a scalar load that closely follows a 128-bit vector store (esp.vst.*, esp.st.*) can return the bytes that
the memory held before the store. This cannot happen on the machine that runs the tests, so the source is checked: in
every asm statement that writes memory from the vector unit, a `fence` comes after the last vector store.
"""
import re
from pathlib import Path

import pytest

NATIVE = Path(__file__).parent.parent / "src/seedsigner/helpers/haller/native"
VECTOR_STORE = re.compile(r"\besp\.(?:vst|st)\.[\w.]+|\besp\.[\w.]+\.st\.(?:incp|ip|xp)\b")


def asm_statements(text):
    """The instructions of each asm statement (its string literals, up to the operands), with its line."""
    text = re.sub(r"/\*.*?\*/", lambda m: "\n" * m.group().count("\n"), text, flags=re.S).replace("\\\n", " \n")
    for m in re.finditer(r"__asm__\s*(?:__volatile__|volatile)?\s*\(", text):
        depth, quoted, i, out = 1, False, m.end(), []
        while depth:
            c = text[i]
            if quoted:
                if c == "\\":
                    out.append(text[i:i + 2])
                    i += 1
                elif c == '"':
                    quoted = False
                else:
                    out.append(c)
            elif c == '"':
                quoted = True
            elif c == ":" and depth == 1:
                break
            else:
                depth += (c == "(") - (c == ")")
            i += 1
        code = "".join(out).replace("\\n", "\n").replace("\\t", " ")
        yield text.count("\n", 0, m.start()) + 1, [s.strip() for s in code.split("\n") if s.strip()]


def unordered(instructions):
    stores = [i for i, s in enumerate(instructions) if VECTOR_STORE.search(s)]
    fences = [i for i, s in enumerate(instructions) if re.match(r"fence\b", s)]
    return bool(stores) and not any(f > stores[-1] for f in fences)


@pytest.mark.parametrize("path", sorted(NATIVE.glob("*.[ch]")), ids=lambda p: p.name)
def test_barrier_after_vector_stores(path):
    assert [line for line, code in asm_statements(path.read_text()) if unordered(code)] == []


STORES = r"""
static inline void read(uint32_t *b)
{
    __asm__ volatile("mv t3, %0\n\t"   /* the four stores of the accumulator */
                     BEFORE
                     "esp.st.qacc.l.l.128.ip t3, 16\n\tesp.st.qacc.l.h.128.ip t3, 16\n\t"
                     "esp.st.qacc.h.l.128.ip t3, 16\n\tesp.st.qacc.h.h.128.ip t3, 16\n\t"
                     AFTER
                     : : "r"(b) : "t3", "memory");
}
"""


@pytest.mark.parametrize("before, after, bad", [("", "", 1), ('"fence rw, rw\\n\\t"', "", 1), ("", '"fence rw, rw\\n\\t"', 0)])
def test_the_check_itself(before, after, bad):
    statements = list(asm_statements(STORES.replace("BEFORE", before).replace("AFTER", after)))
    assert len(statements) == 1 and sum(bool(VECTOR_STORE.search(i)) for i in statements[0][1]) == 4
    assert sum(unordered(code) for _, code in statements) == bad


def test_the_engine_has_vector_code():
    code = [i for _, c in asm_statements((NATIVE / "handwriting.c").read_text()) for i in c]
    assert sum(i.startswith("esp.") for i in code) > 30
