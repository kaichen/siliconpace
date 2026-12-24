"""Keep the on-demand exporter and its cache revision tied to the CLI build."""

import hashlib
from pathlib import Path
import sys

root, output, *files = map(Path, sys.argv[1:])
sources = "".join(
    f'    {{"{path}", R"FLASHASR({(root / path).read_text()})FLASHASR"}},\n'
    for path in sorted(files)
)
revision = hashlib.sha256(sources.encode()).hexdigest()[:16]
output.parent.mkdir(parents=True, exist_ok=True)
output.write_text(
    '#pragma once\nnamespace flash {\n'
    f'inline constexpr char coreml_recipe[] = "full-s6-w8-{revision}";\n'
    'inline constexpr struct CoreMLSource { const char *path, *text; } coreml_sources[] = {\n'
    f'{sources}}};\n}}\n'
)
