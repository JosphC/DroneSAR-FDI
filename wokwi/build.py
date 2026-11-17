"""Builds the firmware and the sensor chips for Wokwi for VS Code (wokwi.toml).

Firmware: arduino-cli requires the directory to have the sketch's name, so sketch.ino and params.h
are copied into a temporary `sketch/` directory. The executable is taken from $ARDUINO_CLI
or from PATH. Requires the esp32:esp32 core and the libraries from libraries.txt. Output: build/.

Chips (--chips): chips/*.chip.c → chips/*.chip.wasm with clang from the Docker image
wokwi/builder-clang-wasm (the same command as the official Wokwi chip template).
Not needed on wokwi.com: the editor compiles the .chip.c files by itself.

Run:  python -m wokwi.build            # firmware
      python -m wokwi.build --chips    # chips (Docker running)
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
CHIPS = HERE / "chips"
FQBN = "esp32:esp32:esp32"
CHIP_IMAGE = "wokwi/builder-clang-wasm:latest"
CLANG_WASM = ["clang", "--target=wasm32-unknown-wasi", "--sysroot", "/opt/wasi-libc", "-nostartfiles",
              "-Wl,--import-memory", "-Wl,--export-table", "-Wl,--no-entry", "-Werror"]


def build_firmware() -> int:
    cli = os.environ.get("ARDUINO_CLI") or shutil.which("arduino-cli")
    if not cli:
        print("arduino-cli not found: set ARDUINO_CLI or add it to PATH", file=sys.stderr)
        return 1
    with tempfile.TemporaryDirectory() as tmp:
        sk = Path(tmp) / "sketch"
        sk.mkdir()
        for f in ("sketch.ino", "params.h"):
            shutil.copy(HERE / f, sk / f)
        return subprocess.call([cli, "compile", "--fqbn", FQBN, "--output-dir", str(HERE / "build"), str(sk)])


def build_chips() -> int:
    if not shutil.which("docker"):
        print("docker not found: the chips are built in the image " + CHIP_IMAGE, file=sys.stderr)
        return 1
    for src in sorted(CHIPS.glob("*.chip.c")):
        wasm = src.name.replace(".chip.c", ".chip.wasm")
        rc = subprocess.call(["docker", "run", "--rm", "-v", f"{CHIPS}:/src", "-w", "/src", CHIP_IMAGE,
                              *CLANG_WASM, "-o", wasm, src.name])
        if rc:
            return rc
        print(f"{src.name} -> {wasm}")
    return 0


if __name__ == "__main__":
    sys.exit(build_chips() if "--chips" in sys.argv[1:] else build_firmware())
