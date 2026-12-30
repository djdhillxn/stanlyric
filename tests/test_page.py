"""Checks on the server for work by hand: what a page gets, what is saved, and who may save."""

import _thread
import json
import threading
from http.client import HTTPConnection

from stan import page


def test_a_page_gets_its_data_and_only_the_page_can_save(tmp_path, monkeypatch, capsys):
    html = tmp_path / "page.html"
    html.write_text("<p>Zoë</p>", encoding="utf-8")
    replies, saved = {}, []

    def ask(url, method, path, **options):
        connection = HTTPConnection(url.removeprefix("http://"))
        connection.request(method, path, **options)
        reply = connection.getresponse()
        return reply.status, reply.read().decode()

    def visit(url):
        def click():
            try:
                replies["page"] = ask(url, "GET", "/")
                replies["data"] = ask(url, "GET", "/data")
                replies["other"] = ask(url, "GET", "/elsewhere")[0]
                for type in ("application/json", "text/plain"):
                    options = {
                        "body": json.dumps({"type": type}),
                        "headers": {"Content-Type": type},
                    }
                    replies[type] = ask(url, "POST", "/save", **options)[0]
            finally:
                _thread.interrupt_main()  # like Ctrl+C

        threading.Thread(target=click).start()

    monkeypatch.setattr(page.webbrowser, "open", visit)
    page.serve(html, lambda: {"saved": len(saved)}, saved.append)
    assert replies == {
        "page": (200, "<p>Zoë</p>"),
        "data": (200, '{"saved": 0}'),
        "other": 404,
        "application/json": 200,
        "text/plain": 415,
    }
    assert saved == [{"type": "application/json"}]
