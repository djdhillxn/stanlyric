"""Checks that API responses are cached and busy servers are waited out."""

import pytest

from stan.sources import client


class Reply:
    headers = {"Retry-After": "7"}

    def __init__(self, status_code):
        self.status_code = status_code

    def raise_for_status(self):
        pass

    def json(self):
        return {"ok": True}


@pytest.fixture
def make_client(tmp_path, monkeypatch):
    waits = []
    monkeypatch.setattr(client.time, "sleep", waits.append)

    def make(statuses, **options):
        api = client.JsonClient("https://example.com/", tmp_path, min_interval=0, **options)
        replies = iter(statuses)
        api.session.get = lambda *args, **kwargs: Reply(next(replies))
        return api, waits

    return make


def test_a_busy_server_is_retried_after_the_wait_it_asks_for(make_client):
    api, waits = make_client([503, 200])
    assert api.get("song", id=1) == {"ok": True}
    assert 7 in waits


def test_a_saved_response_is_reused_until_refresh(make_client):
    api, _ = make_client([200])
    api.get("song", id=1)
    assert api.get("song", id=1) == {"ok": True}  # a second request would run out of replies

    fresh, _ = make_client([200], refresh=True)
    fresh.get("song", id=1)
    with pytest.raises(StopIteration):
        fresh.get("song", id=1)
