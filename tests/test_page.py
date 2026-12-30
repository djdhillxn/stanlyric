"""Checks on how pages are drawn."""

from stan import page


def test_a_page_is_saved_with_its_data_in_it(tmp_path, monkeypatch):
    monkeypatch.setattr(page, "EXPORT", tmp_path / "export")
    html = tmp_path / "page.html"
    html.write_text("<script>__DATA__</script>")
    page.draw(html, ["Zoë", "</script>"], "picture")
    saved = (tmp_path / "export" / "picture.html").read_text()
    assert saved == '<script>["Zoë","<\\/script>"]</script>'
