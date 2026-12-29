"""Local HTTP server for the Taipei CVS Site Selection interactive website."""

from __future__ import annotations

import argparse
import functools
import mimetypes
import webbrowser
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

WEB_DIR = Path(__file__).resolve().parent / "web"

mimetypes.add_type("application/geo+json", ".geojson")
mimetypes.add_type("application/json", ".json")
mimetypes.add_type("application/javascript", ".js")
mimetypes.add_type("text/css", ".css")
mimetypes.add_type("text/html", ".html")


class NoCacheHandler(SimpleHTTPRequestHandler):
    """Serve static assets with explicit UTF-8 / GeoJSON MIME types and no-store caching."""

    extensions_map = {
        **SimpleHTTPRequestHandler.extensions_map,
        ".geojson": "application/geo+json; charset=utf-8",
        ".json": "application/json; charset=utf-8",
        ".js": "application/javascript; charset=utf-8",
        ".css": "text/css; charset=utf-8",
        ".html": "text/html; charset=utf-8",
    }

    def end_headers(self) -> None:
        self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
        self.send_header("Pragma", "no-cache")
        self.send_header("Expires", "0")
        super().end_headers()

    def log_message(self, format: str, *args) -> None:  # noqa: A002
        print(f"[HTTP] {self.address_string()} - {format % args}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Serve the Taipei CVS site-selection web app.")
    parser.add_argument("--port", type=int, default=8000, help="TCP port to bind (default: 8000)")
    parser.add_argument("--host", type=str, default="127.0.0.1", help="Host interface (default: 127.0.0.1)")
    parser.add_argument("--no-open", action="store_true", help="Do not open a browser window automatically")
    args = parser.parse_args()

    if not WEB_DIR.exists():
        raise SystemExit(f"Web directory not found: {WEB_DIR}. Run `python run_all.py` first.")

    handler = functools.partial(NoCacheHandler, directory=str(WEB_DIR))
    server = ThreadingHTTPServer((args.host, args.port), handler)
    url = f"http://{args.host}:{args.port}/"
    print("=" * 64)
    print("台北市便利商店選址分析網站 (Taipei CVS Site Selection)")
    print(f"Serving directory : {WEB_DIR}")
    print(f"Open in browser   : {url}")
    print("Press Ctrl+C to stop.")
    print("=" * 64)

    if not args.no_open:
        try:
            webbrowser.open(url)
        except Exception as exc:  # pragma: no cover
            print(f"[WARN] Could not launch browser automatically: {exc}")

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down server...")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
