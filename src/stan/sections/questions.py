"""Asks a model to split a song into sections and say who performs each one."""

import tomllib
from pathlib import Path

from stan.corpus.songs import aliases
from stan.jobs import question
from stan.sections.sheets import SOMEONE_ELSE

TRIAL = tomllib.loads((Path(__file__).parent / "trial.toml").read_text())
TYPES = ["intro", "verse", "hook", "bridge", "interlude", "outro"]

INSTRUCTIONS = f"""\
You know Eminem's music, and that of the artists around him, inside out. You will get the \
numbered lyrics of one song. Split the song into sections and say who performs each one.

Types of section:
- intro: what comes before the first verse or hook, often spoken
- verse: a main part of the song, usually rapped
- hook: the chorus, with any short lead-in or tag that comes back along with it
- bridge: a sung or rapped passage unlike the verses and the hook, usually late in the song
- interlude: talking or a skit in the middle of the song
- outro: what comes after the last verse or hook, often spoken

How to split:
- The first section starts at line 1. Each section runs until the next one starts, so together \
they cover the whole song.
- Start a new section when the type changes, or when someone else takes over for four lines or \
more. When performers trade shorter lines, keep one section and list them all.
- Blank lines mark stanzas. A verse is often printed as several stanzas, so a blank line alone \
does not start a new section. Some lyrics have no blank lines at all.

Who performs a section:
- List the main voice or voices, and leave out ad-libs, shouts and background vocals.
- Use the names under "Performers" exactly, without the other names in brackets. Not everyone \
there has to appear. Use "{SOMEONE_ELSE}" for any other voice, such as a sample or an uncredited \
singer.
- Characters that a rapper plays count as that rapper. Slim Shady is Eminem, and so is Stan.
- Work it out from what you remember of the song, names and details in the lyrics, each rapper's \
style, and the writers. Rappers mostly write their own verses, but the writers listed can be \
incomplete.
- In a few songs, lines without a number are headings, such as [Chorus]. Trust those.
- Set "sure" to false when the performers are mostly a guess.

Answer with JSON only, in this form:
{{"sections": [{{"first_line": 1, "type": "intro", "performers": ["Name"], "sure": true}}, \
{{"first_line": 5, "type": "verse", "performers": ["Name", "Name"], "sure": false}}]}}
"""


def ask(sheet, trial=False):
    """The question about one song."""
    content, form = describe(sheet), answer_form(sheet)
    return question(sheet["song_id"], sheet["text_id"], INSTRUCTIONS, content, form, trial)


def describe(sheet):
    """The song's credits and its numbered lines, with stanza breaks and headings.

    Headings that name performers are left out, because the answers are checked against them.
    """
    text = [f"Song: {sheet['title']}, by {sheet['artist']} ({sheet['year']})"]
    if sheet["album"]:
        text.append(f"From: {sheet['album']}")
    if sheet["writers"]:
        text.append(f"Writers: {', '.join(sheet['writers'])}")
    text.append("Performers:")
    for name in sheet["performers"]:
        others = aliases(name)
        text.append(f"- {name} (also {', '.join(others)})" if others else f"- {name}")

    stanza = 0
    for line in sheet["lines"]:
        if line["stanza"] != stanza:
            text.append("")
            stanza = line["stanza"]
        if line["heading"] and not line["named"]:
            text.append(line["heading"])
        text.append(f"{line['line']}. {line['text']}")
    return "\n".join(text)


def answer_form(sheet):
    """The JSON schema of an answer."""
    section = {
        "first_line": {"type": "integer", "minimum": 1},
        "type": {"type": "string", "enum": TYPES},
        "performers": {
            "type": "array",
            "items": {"type": "string", "enum": [*sheet["performers"], SOMEONE_ELSE]},
            "minItems": 1,
        },
        "sure": {"type": "boolean"},
    }
    sections = {"type": "array", "items": _record(section), "minItems": 1, "maxItems": 80}
    return _record({"sections": sections})


def _record(properties):
    return {
        "type": "object",
        "properties": properties,
        "required": list(properties),
        "additionalProperties": False,
    }
