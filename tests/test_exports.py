from pathlib import Path

import pandas as pd

from scripts.export_stanlyric_web import to_records, variant_output_path


def test_web_export_output_name_marks_lyrics_mode():
    base = Path("stanlyric_web_index.json")

    assert (
        variant_output_path(base, True).name == "stanlyric_web_index_with_lyrics.json"
    )
    assert (
        variant_output_path(base, False).name
        == "stanlyric_web_index_without_lyrics.json"
    )
    assert (
        variant_output_path(Path("stanlyric_web_index_with_lyrics.json"), False).name
        == "stanlyric_web_index_without_lyrics.json"
    )


def test_web_export_preserves_clean_corpus_version_decisions():
    lyrics = "sometimes I feel the fear of uncertainty stinging clear " * 8
    corpus = pd.DataFrame(
        [
            {"title": "Drive", "artist": "Incubus", "lyrics": lyrics},
            {"title": "Drive [Acoustic]", "artist": "Incubus", "lyrics": lyrics},
        ]
    )

    records = to_records(corpus, min_lyric_chars=1)

    assert records["title"].tolist() == ["Drive", "Drive [Acoustic]"]
