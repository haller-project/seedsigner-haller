"""
    The reader and the dictionary decoder of the handwriting reader, loaded
    once for every reading.
"""
from __future__ import annotations

import threading

_engine = []
_engine_lock = threading.Lock()



def load_engine():
    """
        Loads the reader and the dictionary decoder once, as (reader,
        decoder). Their work buffers are shared: one reading at a time.
    """
    with _engine_lock:
        if not _engine:
            from .decoder import Decoder
            from .word_model import WordModel
            _engine.extend((WordModel(), Decoder()))
    return _engine
