#!/usr/bin/env python3
"""Install this checkout as the current user's macOS login service."""

import os
from pathlib import Path
import plistlib
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
LABEL = "com.siliconpace.paceapi"


def main():
    domain = f"gui/{os.getuid()}"
    plist = Path.home() / "Library" / "LaunchAgents" / f"{LABEL}.plist"
    logs = Path.home() / "Library" / "Logs" / "SiliconPace"
    node, ffmpeg = shutil.which("node"), shutil.which("ffmpeg")
    if not node or not ffmpeg:
        sys.exit("Install Node.js 22+ and FFmpeg before enabling the service.")
    args = [node, str(ROOT / "apps/paceapi/server.mjs"), *sys.argv[1:]]
    if any(flag in sys.argv[1:] for flag in ("-h", "--help", "--check")):
        sys.exit(subprocess.call(args, cwd=ROOT))
    # Validate the new settings before touching an existing agent.
    subprocess.run([*args, "--check"], cwd=ROOT, check=True)
    plist.parent.mkdir(parents=True, exist_ok=True)
    logs.mkdir(parents=True, exist_ok=True, mode=0o700)
    job = {
        "Label": LABEL,
        "ProgramArguments": args,
        "WorkingDirectory": str(ROOT),
        "EnvironmentVariables": {"PATH": f"{Path(ffmpeg).parent}:/usr/bin:/bin:/usr/sbin:/sbin"},
        # Inference runs synchronously on behalf of a waiting LAN client.
        "ProcessType": "Interactive",
        "RunAtLoad": True, "KeepAlive": True, "ThrottleInterval": 10,
        "StandardOutPath": str(logs / "paceapi.log"),
        "StandardErrorPath": str(logs / "paceapi.log"),
    }
    if plist.exists():
        if plistlib.loads(plist.read_bytes()).get("WorkingDirectory") != str(ROOT):
            sys.exit(f"Another checkout owns {plist}.")
        service = f"{domain}/{LABEL}"
        if subprocess.run(["launchctl", "print", service], capture_output=True).returncode == 0:
            subprocess.run(["launchctl", "bootout", "--wait", service], check=True, timeout=45)
    plist.write_bytes(plistlib.dumps(job))
    subprocess.run(["launchctl", "bootstrap", domain, plist], check=True)
    print(f"Installed {domain}/{LABEL} from {ROOT}")


if __name__ == "__main__":
    main()
