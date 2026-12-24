"""Expand local MSL includes and embed the complete source in a C++ header."""

import hashlib
import re
import sys
from pathlib import Path

root, output = map(Path, sys.argv[1:])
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
output.write_text(
    '#pragma once\nnamespace flash {\n'
    f'inline constexpr char shader_source[] = R"FLASH_MSL({source})FLASH_MSL";\n'
    f'inline constexpr char shader_revision[] = "{digest}";\n'
    '}\n'
)
