import numpy as np
import pandas as pd

from src.cohere_embeddings import (
    CohereEmbeddingConfig,
    SongEmbeddingTextConfig,
    assemble_embedding_parts,
    build_embedding_inputs,
    estimate_api_calls,
    estimate_embedding_bytes,
    estimate_minimum_minutes,
    existing_doc_ids,
    final_embedding_matrix_path,
    final_index_path,
    public_metadata_columns,
    write_embedding_part,
)


def test_build_embedding_inputs_prefixes_and_truncates_text():
    corpus = pd.DataFrame(
        {
            "doc_id": ["song_0000000"],
            "title": ["Lose Yourself"],
            "artist": ["Eminem"],
            "lyrics": ["one shot " * 200],
            "source": ["sample"],
            "lyrics_char_len": [len("one shot " * 200)],
        }
    )

    inputs = build_embedding_inputs(
        corpus,
        SongEmbeddingTextConfig(include_title_artist=True, max_chars=80),
    )

    text = inputs.loc[0, "embedding_text"]
    assert text.startswith("Title: Lose Yourself\nArtist: Eminem\nLyrics:\n")
    assert len(text) <= 80
    assert inputs.loc[0, "embedding_text_char_len"] == len(text)


def test_embedding_run_estimates():
    assert estimate_api_calls(36545, batch_size=96) == 381
    assert estimate_embedding_bytes(10, 1024) == 10 * 1024 * 4
    assert estimate_minimum_minutes(3800, inputs_per_minute=1900) == 2
    assert CohereEmbeddingConfig().input_type == "clustering"


def test_write_and_assemble_embedding_parts(tmp_path):
    output_dir = tmp_path / "embeddings"
    metadata = pd.DataFrame(
        {
            "doc_id": ["song_0000000", "song_0000001"],
            "title": ["A", "B"],
            "artist": ["Artist A", "Artist B"],
            "lyrics_char_len": [100, 200],
            "embedding_text_char_len": [120, 220],
            "embedding_text": ["do not persist", "do not persist"],
        }
    )
    embeddings = np.array([[1.0, 0.0, 0.5], [0.0, 1.0, 0.25]], dtype=np.float32)

    write_embedding_part(
        output_dir,
        part_index=0,
        metadata=public_metadata_columns(metadata),
        embeddings=embeddings,
    )

    assert existing_doc_ids(output_dir) == {"song_0000000", "song_0000001"}
    result = assemble_embedding_parts(output_dir)

    assert result["rows"] == 2
    assert result["dimension"] == 3
    assembled = np.load(final_embedding_matrix_path(output_dir), mmap_mode="r")
    assert assembled.shape == (2, 3)
    assert np.allclose(assembled, embeddings)
    import pyarrow.parquet as pq

    index = pq.read_table(final_index_path(output_dir)).to_pandas()
    assert list(index["doc_id"]) == ["song_0000000", "song_0000001"]
    assert "embedding_text" not in index.columns
