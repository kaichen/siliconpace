"""Extract the pinned CrispASR splitter verbatim for native parity tests."""
import sys
from pathlib import Path

source = Path(sys.argv[1]).read_text()
start = source.index("std::vector<std::pair<int, int>> chunks(")
end = source.index("\n// ---- word timestamps", start)
Path(sys.argv[2]).write_text(source[start:end])
