"""The photo decoded for a reading (2592 x 1944 pixels, about 5 MB) and what the reading screen made from it are
freed as soon as HandwrittenReadView is done, by reference counting, not later by the cyclic garbage collector: the
View, its reading screen, the screen's thread and the View's read_function referenced each other, and on a Pi Zero
the memory of the app grew by about 5 MB per photo until a full collection."""
import gc
import weakref
from unittest.mock import MagicMock, patch

import pytest
from PIL import Image

from test_flows_handwriting import HandwrittenScreenTestBase, VALID_MNEMONIC

from handwriting_stub import not_found, stub_reading
from seedsigner.hardware.camera import Camera
from seedsigner.helpers import haller
from seedsigner.views import handwritten_views as hv


class TestPhotoReleased(HandwrittenScreenTestBase):

    @pytest.mark.parametrize("reading", [not_found("NO_WORDS"), stub_reading(VALID_MNEMONIC)])
    def test_photo_freed_without_the_cyclic_collector(self, reading):
        gc.collect()
        gc.disable()
        try:
            hv._PhotoHolder.put(b"jpeg")
            view = hv.HandwrittenReadView()
            photo = Image.new("L", (1944, 2592), 200)
            photo_ref = weakref.ref(photo)
            camera = MagicMock()
            camera.decode_frame.side_effect = lambda *args, **kwargs: photo
            with self.renderer_patch, patch.object(Camera, "get_instance", return_value=camera), \
                    patch.object(haller, "read", lambda image, on_progress=None: reading):
                view.run()
            camera.decode_frame.side_effect = None
            self.mock_renderer.reset_mock()
            view_ref = weakref.ref(view)
            del view, photo
            assert view_ref() is None
            assert photo_ref() is None
        finally:
            gc.enable()
