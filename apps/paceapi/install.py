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
    server = ROOT / "build" / "paceapi"
    ffmpeg = shutil.which("ffmpeg")
    if not os.access(server, os.X_OK):
        sys.exit("Build the server first with cmake --build build --target paceapi.")
    if not ffmpeg:
        sys.exit("Install FFmpeg with fd input support before enabling the service.")
    args = [str(server), *sys.argv[1:]]
    if any(flag.split("=")[0] == "--direct" for flag in sys.argv[1:]):
        sys.exit("Direct mode is not a login service.")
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
