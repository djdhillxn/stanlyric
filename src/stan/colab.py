"""Takes the work to Google Colab and back, through the `stan` folder of your own Google Drive.

The pack for Colab has our code, the questions and the lyrics, so it only goes to that folder.
"""

import re
import shutil
import subprocess
import webbrowser
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import requests

from stan.corpus import load_corpus
from stan.ir.evaluate import list_queries
from stan.jobs import ANSWERS, JOBS, save_job
from stan.meaning import describe, game, pairs
from stan.meaning.build import build_passages
from stan.meaning.passages import load_passages
from stan.paths import PROCESSED, ROOT
from stan.quotes import ask as quotes
from stan.quotes.build import load_links
from stan.sections import questions as sections
from stan.sections.build import build_sections
from stan.sections.sheets import load_sheets
from stan.sections.splits import load_splits
from stan.vectors import save_texts

PACK = ROOT / "data" / "stan.zip"
TABLES = ["songs", "lines", "words"]  # what the code needs on Colab
NOTEBOOK = ROOT / "notebooks" / "run_models.ipynb"
DRIVE = "https://drive.google.com"


def send():
    """Write the questions, put them in Google Drive with our code, and open the notebook."""
    write_questions()
    code = [ROOT / "pyproject.toml", ROOT / "README.md", *(ROOT / "src" / "stan").rglob("*")]
    code = [path for path in code if path.is_file() and "__pycache__" not in path.parts]
    tables = [PROCESSED / f"{name}.parquet" for name in TABLES]
    with ZipFile(PACK, "w", ZIP_DEFLATED) as pack:
        for path in [*code, *tables, *sorted(JOBS.iterdir())]:
            pack.write(path, path.relative_to(ROOT))
    try:
        folder = find_folder()
        folder.mkdir(exist_ok=True)
        for path in (PACK, NOTEBOOK):
            shutil.copy(path, folder)
        print("Everything that Colab needs is in the stan folder of your Google Drive.")
    except OSError:
        print("This terminal may not write to your Google Drive. Make a folder called stan at")
        print(f"{DRIVE} and put {PACK.relative_to(ROOT)} and {NOTEBOOK.relative_to(ROOT)} in it.")

    link = find_notebook()
    print(f"Open the notebook, choose Runtime > Run all, and allow access to your Drive:\n{link}")
    webbrowser.open(link)


def write_questions():
    """The first round of questions, and the texts that need vectors."""
    songs, lines = load_corpus()
    passages = load_passages()
    links = load_links(songs, lines)
    shutil.rmtree(JOBS, ignore_errors=True)
    save_job("sections", [sections.ask(sheet) for sheet in load_sheets().values()])
    save_job("describe", describe.ask_all(songs, passages))
    save_job("quotes", quotes.ask_all(links, songs, lines))
    save_texts("passages", passages["text"])
    save_texts("queries", list_queries(songs, lines)["text"])


def ask_more():
    """Build what the first answers make possible, and write the questions that follow from it."""
    songs, _ = load_corpus()
    sheets = load_sheets()
    _save("sections", build_sections(sheets, load_splits(sheets)))
    passages, topics = build_passages(songs)
    _save("passages", passages)
    _save("topics", topics)
    found = pairs.find_pairs(songs, passages)
    _save("pairs", found)
    save_job("pairs", pairs.ask_all(found, passages))
    rounds = game.make_rounds(songs, passages, topics)
    _save("rounds", rounds)
    save_job("game", game.ask_all(rounds))


def _save(name, table):
    """Save a table here, and next to the answers in Google Drive."""
    table.to_parquet(PROCESSED / f"{name}.parquet", index=False)
    (ANSWERS / "tables").mkdir(exist_ok=True)
    shutil.copy(PROCESSED / f"{name}.parquet", ANSWERS / "tables")


def get(folder=None):
    """Copy what Colab made to data/. Without a folder, it comes from the Google Drive app."""
    try:
        folder = Path(folder).expanduser() if folder else find_folder()
        answers = [*folder.glob("*.jsonl"), *folder.glob("*.npz")]
        tables = list(folder.glob("tables/*.parquet"))
        if not tables:
            raise SystemExit("Colab isn't done yet. If it stopped, choose Runtime > Run all again.")
        for path, target in [(answers, ANSWERS), (tables, PROCESSED)]:
            target.mkdir(parents=True, exist_ok=True)
            for file in path:
                shutil.copy(file, target)
    except OSError:
        raise SystemExit(
            f"This terminal may not read your Google Drive. Download the stan folder at {DRIVE}, "
            "and add where it is: python -m stan get ~/Downloads/stan"
        ) from None


def find_folder():
    """The `stan` folder in the Google Drive app of this Mac, or where it should be."""
    drives = sorted(Path.home().glob("Library/CloudStorage/GoogleDrive-*/My Drive"))
    if not drives:
        raise FileNotFoundError("There is no Google Drive app")
    folders = [drive / "stan" for drive in drives]
    return next((folder for folder in folders if folder.exists()), folders[0])


def find_notebook():
    """The link to the notebook in Colab, or to the copy in Drive if GitHub has an older one."""
    remote = subprocess.run(
        ["git", "remote", "get-url", "origin"], cwd=ROOT, capture_output=True, text=True
    ).stdout
    repo = re.search(r"github\.com[:/](.+?)(?:\.git)?\s*$", remote)[1]
    path = NOTEBOOK.relative_to(ROOT)
    newest = requests.get(f"https://raw.githubusercontent.com/{repo}/main/{path}", timeout=20)
    if newest.text == NOTEBOOK.read_text():
        return f"https://colab.research.google.com/github/{repo}/blob/main/{path}"
    return f"{DRIVE}/drive/search?q={NOTEBOOK.name}"
