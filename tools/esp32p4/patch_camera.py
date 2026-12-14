"""
Camera of the firmware of Keith Mukai for the reading of a handwritten seed (builder a9f865c). Additions only, used by
the module _haller alone; the paths of SeedSigner keep their behavior.
  - camera_entropy.cpp: cam_entropy_set_still_size(w, h), the size of the still of the next session of the camera
    only (read then reset by cam_entropy_start, reset by cam_entropy_stop);
    cam_entropy_stop_keep_still(&len, &w, &h), cam_entropy_stop handing the still latched by the capture over to
    the caller instead of clearing and freeing it: the photo is kept without a copy while the camera releases the
    rest of its memory.
    cam_entropy_still_latched(), true once the still of the capture is latched, without the confirmation of
    get_result() (no review image, no CONFIRM phase): the reading starts at once.
  - cam_pipeline_entropy.c/.h: cam_pipeline_entropy_take_latch(handle, &len), the latched still handed over.
Idempotent; fails if an anchor is missing.   patch_camera.py BUILDER
"""
import sys
from pathlib import Path

B = Path(sys.argv[1]) / "ports/esp32"
CE = B / "camera_entropy/camera_entropy.cpp"
PE = B / "board_common/components/esp-camera-pipeline/components/cam_pipeline_entropy"


def edit(path: Path, mark: str, edits: list):
    s = path.read_text()
    if mark in s:
        return
    for old, new in edits:
        if s.count(old) != 1:
            raise SystemExit(f"{path.name}: anchor found {s.count(old)} times: {old[:60]!r}")
        s = s.replace(old, new)
    path.write_text(s)


# ---- consumer of the pipeline: the latched still handed over
edit(PE / "include/cam_pipeline_entropy.h", "cam_pipeline_entropy_take_latch", [(
    "void cam_pipeline_entropy_resume(cam_pipeline_entropy_handle_t handle);\n",
    "void cam_pipeline_entropy_resume(cam_pipeline_entropy_handle_t handle);\n\n"
    "/* Hands the image latched by the last capture() over to the caller (NULL if none), who clears it and frees it\n"
    " * with heap_caps_free(); *len: its bytes. The consumer keeps no image after it: to call just before destroy(). */\n"
    "uint8_t *cam_pipeline_entropy_take_latch(cam_pipeline_entropy_handle_t handle, size_t *len);\n")])
edit(PE / "src/cam_pipeline_entropy.c", "cam_pipeline_entropy_take_latch", [(
    "void cam_pipeline_entropy_destroy(cam_pipeline_entropy_handle_t handle) {\n",
    """uint8_t *cam_pipeline_entropy_take_latch(cam_pipeline_entropy_handle_t handle, size_t *len) {
    if (!handle) {
        return NULL;
    }
    uint8_t *latch = NULL;
    xSemaphoreTake(handle->state_mutex, portMAX_DELAY);
    if (handle->captured && handle->latch) {
        latch = handle->latch;
        *len = handle->result_len;
        handle->latch = NULL;
        handle->latch_cap = 0;
        handle->result_len = 0;
        handle->captured = false;
    }
    xSemaphoreGive(handle->state_mutex);
    return latch;
}

void cam_pipeline_entropy_destroy(cam_pipeline_entropy_handle_t handle) {
""")])

# ---- camera_entropy: still size for one session, stop keeping the still
s = CE.read_text()
if "cam_entropy_set_still_size" not in s:
    anchor = "#ifndef BOARD_ENTROPY_STILL_H\n#define BOARD_ENTROPY_STILL_H BOARD_ENTROPY_STILL_DIM\n#endif\n"
    assert s.count(anchor) == 1, "camera_entropy.cpp: definitions of the still not found"
    s = s.replace(anchor, anchor + """
/* Handwritten seed (tools/esp32p4/patch_camera.py of the SeedSigner fork with the Haller reader): the size of the still asked for the next session of
 * the camera only (0 x 0: the size of the board above). Read then reset by cam_entropy_start(), reset by
 * cam_entropy_stop(): the other paths keep the still of the board. */
static uint32_t s_req_still_w = 0, s_req_still_h = 0;
extern "C" void cam_entropy_set_still_size(uint32_t w, uint32_t h)
{
    s_req_still_w = w;
    s_req_still_h = h;
}
""", 1)
    a = s.index("const char *cam_entropy_start(")
    b = s.index("void cam_entropy_stop(void)", a)
    body = s[a:b]
    assert body.count("BOARD_ENTROPY_STILL_W") == 4 and body.count("BOARD_ENTROPY_STILL_H") == 4, "cam_entropy_start"
    body = body.replace("BOARD_ENTROPY_STILL_W", "still_w").replace("BOARD_ENTROPY_STILL_H", "still_h")
    start = "    if (s_running) {\n        return NULL;  /* idempotent */\n    }\n"
    assert body.count(start) == 1, "cam_entropy_start: start not found"
    body = body.replace(start, start + "    /* handwritten seed: the size asked by cam_entropy_set_still_size, for this session only */\n"
        "    const uint32_t still_w = s_req_still_w ? s_req_still_w : (uint32_t)BOARD_ENTROPY_STILL_W;\n"
        "    const uint32_t still_h = s_req_still_w ? s_req_still_h : (uint32_t)BOARD_ENTROPY_STILL_H;\n"
        "    s_req_still_w = s_req_still_h = 0;\n", 1)
    s = s[:a] + body + s[b:]
    stop = "    s_still_h = 0;\n    s_await_confirm = false;\n"
    assert s.count(stop) == 1, "cam_entropy_stop: reset not found"
    s = s.replace(stop, stop + "    s_req_still_w = s_req_still_h = 0;   /* handwritten seed */\n", 1)
if "cam_entropy_stop_keep_still" not in s:
    anchor = "bool cam_entropy_is_running(void)\n{\n"
    assert s.count(anchor) == 1, "camera_entropy.cpp: cam_entropy_is_running not found"
    s = s.replace(anchor, """/* Handwritten seed: cam_entropy_stop(), the still latched by the last capture handed over to the caller (NULL if
 * none) with its bytes and size, instead of cleared and freed. The caller clears it and frees it (heap_caps_free). */
extern "C" uint8_t *cam_entropy_stop_keep_still(size_t *len, uint32_t *w, uint32_t *h)
{
    uint8_t *still = NULL;
    if (s_running && s_entropy) {
        still = cam_pipeline_entropy_take_latch(s_entropy, len);
        *w = s_still_w;
        *h = s_still_h;
    }
    cam_entropy_stop();
    return still;
}

""" + anchor, 1)
if "cam_entropy_still_latched" not in s:
    anchor = "bool cam_entropy_is_running(void)\n{\n"
    assert s.count(anchor) == 1, "camera_entropy.cpp: cam_entropy_is_running not found"
    s = s.replace(anchor, """/* Handwritten seed: true once the still of the last capture is latched. Unlike cam_entropy_get_result(), builds no
 * review image and leaves the CAPTURING phase: the photo goes straight to the reading, without confirmation. */
extern "C" bool cam_entropy_still_latched(void)
{
    return s_running && s_entropy && cam_pipeline_entropy_get_result(s_entropy, NULL, NULL, NULL, NULL, NULL);
}

""" + anchor, 1)
CE.write_text(s)
print("camera: still size of one session and stop that keeps the still added")
