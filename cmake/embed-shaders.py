"""Expand local MSL includes and embed the complete source in a C++ header."""

import hashlib
import re
import subprocess
import sys
import tempfile
from pathlib import Path

root, output = map(Path, sys.argv[1:3])
seen = set()


def expand(path):
    path = path.resolve()
    if path in seen:
        return ""
    seen.add(path)
    result = []
    for line in path.read_text().splitlines(keepends=True):
        match = re.fullmatch(r'\s*#\s*include\s+"([^"]+)"\s*', line)
        result.append(expand(path.parent / match[1]) if match else line)
    return "".join(result) + "\n"


source = "#define FLASH_MSL 1\n" + expand(root / "common.metal")
for path in sorted(root.glob("*.metal")):
    source += expand(path)
digest = hashlib.sha256(source.encode()).hexdigest()
output.parent.mkdir(parents=True, exist_ok=True)
library = b""
if "--precompile" in sys.argv:
    xcrun = ["xcrun", "-sdk", "macosx"]
    if (subprocess.run(xcrun + ["metal", "--version"], capture_output=True).returncode or
            subprocess.run(xcrun + ["-find", "metallib"], capture_output=True).returncode):
        print("Metal Toolchain unavailable, embedding runtime source only", file=sys.stderr)
    else:
        with tempfile.TemporaryDirectory(dir=output.parent) as work:
            Path(work, "all.metal").write_text(source)
            # Safe mode defaults to within-expression contraction, as in MTLMathModeSafe.
            subprocess.run(xcrun + ["metal", "-std=metal3.1", "-fmetal-math-mode=safe",
                           "-fmetal-math-fp32-functions=precise",
                           "-Wno-c++17-extensions", "-Wno-pragma-once-outside-header",
                           "-DMIXED_K=1", "-DLOW_Q3_K=1", "-DLOW_Q4_K=1",
                           "-c", "all.metal", "-o", "all.air"], cwd=work, check=True)
            subprocess.run(xcrun + ["metallib", "all.air", "-o", "all.metallib"], cwd=work, check=True)
            library = Path(work, "all.metallib").read_bytes()

binary = "".join('"' + "".join(f"\\x{b:02x}" for b in library[i:i+64]) + '"\n'
                 for i in range(0, len(library), 64))
output.write_text(
    '#pragma once\nnamespace flash {\n'
    f'inline constexpr char shader_library[] = ""\n{binary};\n'
    f'inline constexpr char shader_source[] = R"FLASH_MSL({source})FLASH_MSL";\n'
    f'inline constexpr char shader_revision[] = "{digest}";\n'
    '}\n'
)
