"""Tests the plays against what else shows that people like a song: charts, awards and a record."""

import numpy as np

# Guinness calls it the most streamed song on Spotify that was never a single:
# https://www.guinnessworldrecords.com/world-records/709237-most-streamed-non-single-on-spotify
RECORD = "the-eminem-show/till-i-collapse"
HIT = 10  # in the US chart


def score_crowd(crowd, songs):
    """What the checks say, each with the least that it should be."""
    albums = crowd.dropna(subset="place").merge(songs[["song_id", "album"]])
    cuts = albums[~albums["single"]].set_index("song_id")["pick"]
    most_played = albums.groupby("album")["plays"].rank(pct=True) > 2 / 3
    hits = albums["us_peak"] <= HIT

    awards = albums.dropna(subset="us_award").assign(sales=lambda rows: np.log2(rows["us_award"]))
    inside = awards.groupby("album")[["sales", "pick"]].transform(
        lambda values: values - values.mean()
    )
    return {
        f"Place of 'Till I Collapse among the {len(cuts)} songs that were never singles (1 to 3)": (
            f"{cuts.rank(ascending=False)[RECORD]:.0f}"
        ),
        f"US top-{HIT} hits in the most played third of their album (at least 75%)": (
            f"{(hits & most_played).sum()} of {hits.sum()}"
        ),
        "Rank correlation with US sales awards inside each album (at least 0.5)": (
            f"{inside['sales'].corr(inside['pick'], method='spearman'):.2f}"
        ),
    }
