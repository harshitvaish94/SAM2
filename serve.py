#!/usr/bin/env python3
"""
serve.py — Static file server for the SAM2 Plant Dashboard
===========================================================

Usage:
  python serve.py          →  http://localhost:8080
  python serve.py 9000     →  http://localhost:9000

Serves the project folder as a static website. No extra dependencies needed.
Automatically opens the browser on startup.
"""

import http.server
import socketserver
import webbrowser
import sys
import os

PORT      = int(sys.argv[1]) if len(sys.argv) > 1 else 8080
DIRECTORY = os.path.dirname(os.path.abspath(__file__))


class Handler(http.server.SimpleHTTPRequestHandler):
    """Serves from the project root directory with reduced noise logging."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=DIRECTORY, **kwargs)

    def log_message(self, fmt, *args):
        # Suppress individual tile image requests to keep the console readable;
        # they are very frequent while panning/zooming the map.
        path = str(args[0]) if args else ""
        if "GET /images/" in path:
            return
        timestamp = self.log_date_time_string()
        print(f"  [{timestamp}]  {fmt % args}")

    def end_headers(self):
        # Allow cross-origin fetch (needed if opened as a file:// URL elsewhere)
        self.send_header("Access-Control-Allow-Origin", "*")
        super().end_headers()


def main():
    print("=" * 50)
    print("  SAM2 Farm Intelligence Dashboard")
    print("=" * 50)
    dir_short = DIRECTORY if len(DIRECTORY) <= 40 else "..." + DIRECTORY[-39:]
    print(f"  Dir : {dir_short}")
    print(f"  URL : http://localhost:{PORT}")
    print("  Stop: Ctrl+C")
    print("=" * 50)
    print()

    # Validate that plants.geojson exists and has features
    geojson_path = os.path.join(DIRECTORY, "plants.geojson")
    if not os.path.exists(geojson_path):
        print("  [!] plants.geojson not found.")
        print("      Run:  python generate_geojson.py  first.\n")
    else:
        import json
        with open(geojson_path) as f:
            gj = json.load(f)
        count = len(gj.get("features", []))
        if count == 0:
            print("  [!] plants.geojson has 0 features.")
            print("      Run:  python generate_geojson.py  first.\n")
        else:
            print(f"  [OK] plants.geojson ready: {count:,} plants\n")

    with socketserver.TCPServer(("", PORT), Handler) as httpd:
        try:
            webbrowser.open(f"http://localhost:{PORT}")
            httpd.serve_forever()
        except KeyboardInterrupt:
            print("\n\n  Server stopped.")


if __name__ == "__main__":
    main()
