"""Runs Stan from start to finish. The steps, in order:

send   take the questions for the models to Google Colab, and open the notebook
get    bring back what Colab made, build everything, and open the page with the results
build  only build everything and open the page. This works without Colab too
more   write the questions that follow from the first answers. The notebook does this
"""

import argparse
import webbrowser

from stan.colab import ask_more, get, send
from stan.paths import EXPORT
from stan.results import build


def main():
    parser = argparse.ArgumentParser(
        prog="python -m stan",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("step", choices=["send", "get", "build", "more"])
    parser.add_argument("folder", nargs="?", help="where the stan folder is, if not in the app")
    args = parser.parse_args()
    if args.step == "send":
        send()
    elif args.step == "more":
        ask_more()
    else:
        if args.step == "get":
            get(args.folder)
        build()
        webbrowser.open((EXPORT / "index.html").as_uri())


if __name__ == "__main__":
    main()
