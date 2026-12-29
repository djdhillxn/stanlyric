"""Lays a song out as numbered lines with stanzas, times, and performers where a heading names them.

The chosen text is the only copy of the words. Timing files are often censored or break their
lines in other places, so times are carried over word by word. Stanza breaks and the names in
headings can be borrowed from another version in the same way.
"""

import re
from difflib import SequenceMatcher
from itertools import chain
from math import ceil

import pandas as pd
import yaml

from stan.text import plain

TIMESTAMP = re.compile(r"\[(\d+):(\d+(?:\.\d+)?)\]\s*")

# Printed with the lyrics but not sung: "[Chorus]", "Verse 1: Proof", "(Hook: 2X)", "*Laughter*".
HEADING = re.compile(
    r"\[.*\]|\{.*\}|\*\w.*\w\*"
    r"|\(?(?:intro|verse|chorus|hook|bridge|outro)(?: \d\w?)?(?: ?[:+].*)?\)?",
    re.I,
)
WORD = re.compile(r"[^\s-]+-*")  # a hyphen splits words, as it does in word files
ALIKE = 0.75  # how much of two versions must match before one can lend the other its details
SAME_TEXT = 0.95  # how much must match for a text to count as a corrected copy of an older one
MISSING = (float("nan"), float("nan"))


def lay_out(version, people):
    """Return a version's lines, its words, and whether it is timed by "word", by "line" or not.

    `people` has every name a heading can use for the performers, in lower case, and whose it is.
    """
    lines = split_lines(version["text"], people)
    words = _each_word(lines)
    if lines["stanza"].max() == 1:
        lines["stanza"] = _borrow_stanzas(words, version["texts"], people)
    words, precision = _add_times(words, version)
    times = words.groupby("line").agg(start=("start", "first"), end=("end", "last"))
    lines = lines.join(times, on="line")
    lines["named"] = _find_performers(words, version["texts"], people)
    words["stanza"] = words["line"].map(lines.set_index("line")["stanza"])
    if precision != "word":
        words["start"] = float("nan")  # spread evenly over the line, so not a real time
    return lines, words[["line", "stanza", "start", "text"]], precision


def split_lines(text, people):
    """Number the lines and stanzas of a text. A heading goes with the line below it."""
    rows, stanza, new_stanza, heading = [], 0, True, None
    for line in map(str.strip, text.splitlines()):
        if not line or _is_heading(line, people):
            new_stanza, heading = True, line or heading
            continue
        speaker, _, said = line.partition(": ")
        if said and speaker.lower() in people:
            heading, line = speaker, said
        stanza += new_stanza
        rows.append({"line": len(rows) + 1, "stanza": stanza, "heading": heading, "text": line})
        new_stanza, heading = False, None
    return pd.DataFrame(rows)


def _is_heading(line, people):
    names = re.split(r" ?[,&+] ", line.strip("()").lower())
    return bool(HEADING.fullmatch(line)) or (line[0] == "(" and people.keys() >= set(names))


def _each_word(lines):
    """One row per word, with the line and stanza it is in."""
    words = lines.assign(text=lines["text"].map(WORD.findall)).explode("text")
    return words.dropna(subset="text").reset_index(drop=True)[["line", "stanza", "text"]]


def carry_over(words, source):
    """Add to each word what another version says about it, or return None if they differ a lot."""
    counterparts, same = _match(_by_line(words), _by_line(source))
    if same < ALIKE * len(words):
        return None
    first, last = zip(*counterparts, strict=True)
    columns = source.columns.difference(["line", "text"])
    return words.assign(
        **{c: source[c].reindex(last if c == "end" else first).to_numpy() for c in columns}
    )


def _by_line(words):
    """The words of each line in a form that ignores case and punctuation."""
    letters = words["text"].str.lower().str.replace(r"[^a-z0-9']", "", regex=True)
    return letters.groupby(words["line"]).agg(tuple).tolist()


def _match(ours, theirs):
    """Pair each of our words with its first and last counterpart, and count the exact matches.

    Whole lines are matched first, because the words of a hook come back many times.
    """
    pairs, same, before = [], 0, 0
    for _, i, i_end, j, j_end in _compare(ours, theirs):
        left, right = (list(chain(*lines)) for lines in (ours[i:i_end], theirs[j:j_end]))
        for tag, k, k_end, m, m_end in _compare(left, right):
            # A censored or respelled word stands where the original does.
            ratio = (m_end - m) / max(k_end - k, 1)
            for n in range(k_end - k):
                first, last = int(n * ratio), ceil((n + 1) * ratio) - 1
                found = (before + m + first, before + m + last) if ratio >= 0.5 else MISSING
                pairs.append(found)
            same += (k_end - k) * (tag == "equal")
        before += len(right)
    return pairs, same


def _compare(one, other):
    return SequenceMatcher(None, one, other, autojunk=False).get_opcodes()


def _borrow_stanzas(words, texts, people):
    """Stanza numbers for each line, from the closest text that has stanza breaks."""
    layouts = [_each_word(split_lines(text, people)) for text in texts]
    found = [carry_over(words, layout) for layout in layouts if layout["stanza"].max() > 2]
    found = [match["stanza"] for match in found if match is not None]
    if not found:
        return 1
    closest = max(found, key=lambda stanza: stanza.notna().sum())
    by_line = closest.groupby(words["line"]).first().ffill().bfill()
    return by_line.rank(method="dense").astype(int).to_numpy()


def _find_performers(words, texts, people):
    """Who performs each line, from the text whose headings name someone for the most lines."""
    best = pd.Series(dtype=object)
    for text in texts if len(set(people.values())) > 1 else []:
        lines = split_lines(text, people)
        headings = lines.drop_duplicates("stanza").set_index("stanza")["heading"]
        # With more than one heading in a stanza, people take turns speaking.
        headings = headings[lines.groupby("stanza")["heading"].count() == 1].dropna()
        performers = headings.map(lambda heading: _performers(heading, people)).dropna()
        match = None if performers.empty else carry_over(words, _each_word(lines))
        if match is not None:
            named = match["stanza"].groupby(words["line"]).first().map(performers)
            best = max(best, named, key=lambda column: column.count())
    return best.reindex(words["line"].unique()).to_numpy()


def _performers(heading, people):
    """The performers in a heading such as "[Verse 1: Proof & Bizarre]", if all are known."""
    # Whoever is in a second pair of brackets only joins in: "[Proof + (Kon Artis)]".
    names = re.sub(r"\(.*?(\)|$)", "", heading.strip("()[]{}: ")).lower().rpartition(":")[2]
    names = {name.strip() for name in re.split(r"[,&+]| and ", names)} - {""}
    if names and people.keys() >= names:
        return list(dict.fromkeys(who for name, who in people.items() if name in names))


def trace_lines(lines, older):
    """The line of an older text that each line comes from, or None if too many words changed.

    A line that is new goes with the one above it.
    """
    now, before = (
        _each_word(pd.DataFrame({"line": range(1, len(text) + 1), "stanza": 1, "text": text}))
        for text in (lines, older)
    )
    counterparts, same = _match(_by_line(now), _by_line(before))
    if same < SAME_TEXT * max(len(now), len(before)):
        return None
    was = before["line"].reindex([first for first, _ in counterparts]).set_axis(now["line"])
    was = was.groupby(level=0).first().reindex(range(1, len(lines) + 1))
    return was.ffill().fillna(0).tolist()


def _add_times(words, version):
    """Time the words from the version's word file if it covers them, or else from its lines."""
    if version["timed"]:
        files = [("line", _line_times(version["synced"]))]
        if version["word_timed"]:
            files.insert(0, ("word", _word_times(version["word_file"])))
        for precision, file in files:
            timed = carry_over(words, file)
            if timed is not None and timed["start"].notna().mean() > 0.95:
                return timed.round({"start": 3, "end": 3}), precision
    return words.assign(start=float("nan"), end=float("nan")), None


def _word_times(file):
    # The base loader keeps every value as text. Others turn the words "no" and "on" into
    # true or false.
    rows = []
    for number, line in enumerate(yaml.load(file, yaml.CBaseLoader)["lines"]):
        words = [plain(word["text"]).strip() for word in line["words"]]
        times = [int(word["start_ms"]) / 1000 for word in line["words"]]
        times.append(int(line["end_ms"]) / 1000)
        rows += [(number, *word) for word in zip(words, times, times[1:], strict=False)]
    return pd.DataFrame(rows, columns=["line", "text", "start", "end"])


def _line_times(synced):
    """Spread each line's words evenly up to the next timestamp."""
    rows, stamps = [], parse_stamps(synced)
    for number, (start, text) in enumerate(stamps):
        end, _ = stamps[min(number + 1, len(stamps) - 1)]
        words = WORD.findall(text)
        pace = (end - start) / max(len(words), 1)
        rows += [(number, w, start + n * pace, start + (n + 1) * pace) for n, w in enumerate(words)]
    times = pd.DataFrame(rows, columns=["line", "text", "start", "end"])
    # Nothing says when the last line ends.
    return times.assign(end=times["end"].where(times["end"] > times["start"]))


def parse_stamps(synced):
    """(start in seconds, text) for each line of an LRC file. Blank text marks a pause."""
    return [
        (int(stamp[1]) * 60 + float(stamp[2]), plain(line[stamp.end() :]).strip())
        for line in (synced or "").splitlines()
        if (stamp := TIMESTAMP.match(line))
    ]
