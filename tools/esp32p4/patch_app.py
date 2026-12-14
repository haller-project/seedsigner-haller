"""
Adds the reading of a handwritten seed to the SeedSigner application of Keith Mukai (deps/seedsigner of the builder,
fd9ba8fc), as on the Raspberry Pi (branch detector-prod of the fork): the setting "Handwritten seeds" (advanced,
disabled by default) and, when it is enabled, the entry "Scan written seed" in "Load a seed" (second) and in the
seed selection of the flows (after "Scan a seed"); and, with it, "Word Check Code" in the backup options of a seed of
12 to 24 English words (experimental). The views and the modules are copied by installer.sh.
Idempotent; fails if an anchor is missing.   patch_app.py SEEDSIGNER_SRC (…/deps/seedsigner/src/seedsigner)
"""
import sys
from pathlib import Path

ROOT = Path(sys.argv[1])
MARK = "SETTING__HANDWRITTEN_SEEDS"


def patch(path: str, edits: list):
    p = ROOT / path
    s = p.read_text()
    if MARK in s:
        return
    for old, new in edits:
        if s.count(old) != 1:
            raise SystemExit(f"{path}: anchor found {s.count(old)} times: {old[:60]!r}")
        s = s.replace(old, new)
    p.write_text(s)


patch("models/settings_definition.py", [
    ('    SETTING__ELECTRUM_SEEDS = "electrum_seeds"\n',
     '    SETTING__ELECTRUM_SEEDS = "electrum_seeds"\n    SETTING__HANDWRITTEN_SEEDS = "handwritten_seeds"\n'),
    ('''                      abbreviated_name="electrum",
                      display_name=_mft("Electrum seeds"),
                      help_text=_mft("Native Segwit only"),
                      visibility=SettingsConstants.VISIBILITY__ADVANCED,
                      default_value=SettingsConstants.OPTION__DISABLED),
''', '''                      abbreviated_name="electrum",
                      display_name=_mft("Electrum seeds"),
                      help_text=_mft("Native Segwit only"),
                      visibility=SettingsConstants.VISIBILITY__ADVANCED,
                      default_value=SettingsConstants.OPTION__DISABLED),

        SettingsEntry(category=SettingsConstants.CATEGORY__FEATURES,
                      attr_name=SettingsConstants.SETTING__HANDWRITTEN_SEEDS,
                      abbreviated_name="handwritten",
                      display_name=_mft("Handwritten seeds"),
                      visibility=SettingsConstants.VISIBILITY__ADVANCED,
                      default_value=SettingsConstants.OPTION__DISABLED),
'''),
])

SCAN = '    SCAN_HANDWRITTEN = ButtonOption("Scan written seed", FontAwesomeIconConstants.CAMERA)\n'
ENABLED = "self.settings.get_value(SettingsConstants.SETTING__HANDWRITTEN_SEEDS) == SettingsConstants.OPTION__ENABLED"
patch("views/seed_views.py", [
    # seed selection of the flows (verify an address, sign a message)
    ('    SCAN_SEED = ButtonOption("Scan a seed", SeedSignerIconConstants.QRCODE)\n',
     '    SCAN_SEED = ButtonOption("Scan a seed", SeedSignerIconConstants.QRCODE)\n' + SCAN),
    ('''        button_data.append(self.SCAN_SEED)
        button_data.append(self.TYPE_12WORD)''', f'''        button_data.append(self.SCAN_SEED)
        if {ENABLED}:
            button_data.append(self.SCAN_HANDWRITTEN)
        button_data.append(self.TYPE_12WORD)'''),
    ('''        if button_data[selected_menu_num] == self.SCAN_SEED:
            from seedsigner.views.scan_views import ScanView
            return Destination(ScanView)
''', '''        if button_data[selected_menu_num] == self.SCAN_SEED:
            from seedsigner.views.scan_views import ScanView
            return Destination(ScanView)

        elif button_data[selected_menu_num] == self.SCAN_HANDWRITTEN:
            from seedsigner.views.handwritten_views import HandwrittenScanView
            return Destination(HandwrittenScanView)
'''),
    # the Word Check Code to write under the words (experimental), on request from the backup options
    ('    EXPORT_SEEDQR = ButtonOption("Export as SeedQR")\n',
     '    EXPORT_SEEDQR = ButtonOption("Export as SeedQR")\n    CHECK_CODE = ButtonOption("Word Check Code")\n'),
    ("""        if self.seed.seedqr_supported:
            button_data.append(self.EXPORT_SEEDQR)

        selected_menu_num = self.run_button_list_screen(
            title=_("Backup Seed"),""", f"""        if self.seed.seedqr_supported:
            button_data.append(self.EXPORT_SEEDQR)

        from seedsigner.views.handwritten_views import HandwrittenCheckCodeView
        if {ENABLED} and HandwrittenCheckCodeView.available(self.seed):
            button_data.append(self.CHECK_CODE)

        selected_menu_num = self.run_button_list_screen(
            title=_("Backup Seed"),"""),
    ("""        elif button_data[selected_menu_num] == self.EXPORT_SEEDQR:
            return Destination(SeedTranscribeSeedQRFormatView, view_args={"seed": self.seed})
""", """        elif button_data[selected_menu_num] == self.EXPORT_SEEDQR:
            return Destination(SeedTranscribeSeedQRFormatView, view_args={"seed": self.seed})

        elif button_data[selected_menu_num] == self.CHECK_CODE:
            return Destination(HandwrittenCheckCodeView, view_args={"seed": self.seed})
"""),
    # "Load a seed"
    ('    SEED_QR = ButtonOption("Scan a SeedQR", SeedSignerIconConstants.QRCODE)\n',
     '    SEED_QR = ButtonOption("Scan a SeedQR", SeedSignerIconConstants.QRCODE)\n' + SCAN),
    ('''            self.TYPE_24WORD,
        ]

        if self.settings.get_value(SettingsConstants.SETTING__ELECTRUM_SEEDS)''', f'''            self.TYPE_24WORD,
        ]

        if {ENABLED}:
            button_data.insert(1, self.SCAN_HANDWRITTEN)

        if self.settings.get_value(SettingsConstants.SETTING__ELECTRUM_SEEDS)'''),
    ('''            from .scan_views import ScanSeedQRView
            return Destination(ScanSeedQRView)
''', '''            from .scan_views import ScanSeedQRView
            return Destination(ScanSeedQRView)

        elif button_data[selected_menu_num] == self.SCAN_HANDWRITTEN:
            from .handwritten_views import HandwrittenScanView
            return Destination(HandwrittenScanView)
'''),
])
print("application: reading of a handwritten seed added")
