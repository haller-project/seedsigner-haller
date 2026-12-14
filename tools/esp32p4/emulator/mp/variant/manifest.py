# PC emulator of the ESP32-P4 application: the frozen modules of the board (manifest of the board
# WAVESHARE_ESP32_P4_WIFI6_TOUCH_LCD_43 of the builder), on top of the unix port.
# BUILDER: the builder (environment variable), frozen_app prepared by tools/stage_frozen_app.py of the builder.
import os

B = os.environ["BUILDER"]
include("$(PORT_DIR)/variants/manifest.py")
require("logging")
module("hmac.py", base_path=B + "/deps/third-party")
package("urtypes", base_path=B + "/deps/third-party")
module("hashlib.py", base_path=B + "/deps/third-party")
module("seedsigner_lvgl_screens.py", base_path=B + "/deps/third-party")
package("seedsigner", base_path=B + "/frozen_app")
package("embit", base_path=B + "/frozen_app")
module("seedsigner_frozen_build.py", base_path=B + "/frozen_app")
