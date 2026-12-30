"""Opens a page on this computer for work that needs a person, and saves what they did."""

import json
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Lock


def serve(page, load, save):
    """Show an HTML file in the browser until Ctrl+C is pressed.

    The page fetches "data", which is what `load` returns, and `save` gets each thing it posts.
    """
    saving = Lock()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path == "/":
                self.reply("text/html; charset=utf-8", page.read_bytes())
            elif self.path == "/data":
                self.reply("application/json", json.dumps(load()).encode())
            else:
                self.send_error(404)

        def do_POST(self):
            # Other websites can't send this type here, so they can't change the labels.
            if self.headers["Content-Type"] != "application/json":
                return self.send_error(415)
            posted = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            with saving:
                save(posted)
            self.reply("application/json", b"{}")

        def reply(self, type, body):
            self.send_response(200)
            self.send_header("Content-Type", type)
            self.send_header("Content-Length", len(body))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        url = f"http://127.0.0.1:{server.server_port}"
        print(f"The page is at {url}\nPress Ctrl+C here when you're done.")
        webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            print()
