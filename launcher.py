"""
launcher.py - starts the HI-AWSM server and opens the application in Microsoft Edge (or Google Chrome).

The browser is opened only AFTER the server answers on its port, so you never see a "site can't be reached" page.
Set the environment variable HIAWSM_NO_BROWSER=1 to start the server without opening a browser.
"""
import os
import socket
import subprocess
import sys
import threading
import time
import webbrowser

import config as C


def _program_dirs():
    dirs = []
    for var in ("ProgramFiles(x86)", "ProgramFiles", "LOCALAPPDATA"):
        v = os.environ.get(var)
        if v:
            dirs.append(v)
    return dirs


def find_browsers():
    """Returns [(name, path)] of Microsoft Edge and Google Chrome executables found on this computer (Edge first)."""
    found = []
    edge = [os.path.join(d, "Microsoft", "Edge", "Application", "msedge.exe") for d in _program_dirs()]
    chrome = [os.path.join(d, "Google", "Chrome", "Application", "chrome.exe") for d in _program_dirs()]
    for name, paths in (("Microsoft Edge", edge), ("Google Chrome", chrome)):
        for p in paths:
            if os.path.exists(p):
                found.append((name, p)); break
    return found


def open_in_browser(url, finder=find_browsers, popen=subprocess.Popen, fallback=webbrowser.open):
    """Edge first, then Chrome, then the system default browser.  Returns the name of the browser used (or None)."""
    for name, path in finder():
        try:
            popen([path, url])
            return name
        except OSError:
            continue
    try:
        return "default browser" if fallback(url) else None
    except Exception:
        return None


def wait_for_port(host, port, timeout=60.0):
    end = time.time() + timeout
    while time.time() < end:
        try:
            with socket.create_connection((host, port), timeout=1):
                return True
        except OSError:
            time.sleep(0.4)
    return False


def main():
    from app import create_app
    host, port = C.Config.HOST, C.Config.PORT
    url = f"http://{host}:{port}"
    app = create_app()
    print("=" * 62)
    print("  HI-AWSM - Smart Women Safety Intelligence System")
    print(f"  Running at {url}")
    print("  Keep this window open while you use the application.")
    print("  Press Ctrl+C to stop the server.")
    print("=" * 62)
    if os.environ.get("HIAWSM_NO_BROWSER") != "1":
        def opener():
            if wait_for_port(host, port):
                used = open_in_browser(url)
                print(f"  Opened {url} in {used}." if used else f"  Could not open a browser automatically. Open {url} yourself.")
        threading.Thread(target=opener, daemon=True).start()
    app.run(host=host, port=port, debug=False, use_reloader=False, threaded=True)


if __name__ == "__main__":
    main()
