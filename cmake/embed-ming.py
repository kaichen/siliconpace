"""Embed the pinned Ming download manifests in the native speech CLI."""

import json
from pathlib import Path
import runpy
import sys

root, output = map(Path, sys.argv[1:])
manifest = runpy.run_path(str(root / "scripts/fetch_ming_tts.py"))["manifest"]
lines = [
    "#pragma once",
    "namespace ming::manifest {",
    "struct File { const char *name, *sha256, *url; };",
]
for precision in ("bf16", "q4", "q8"):
    files, base = manifest(None if precision == "bf16" else precision)
    lines.append(f"inline constexpr File {precision}[] = {{")
    for name, sha256 in files.items():
        values = (name, sha256, f"{base}/{name}")
        lines.append("    {" + ", ".join(map(json.dumps, values)) + "},")
    lines.append("};")
lines.append("}")
output.parent.mkdir(parents=True, exist_ok=True)
output.write_text("\n".join(lines) + "\n")
