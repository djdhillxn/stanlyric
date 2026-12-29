"""Builds, evaluates, and exports the Eminem lyric retrieval index and signature insights.

evaluate  benchmark unigram vs slang-normalized vs phrase-bigram BM25 across 429 songs
export    write lyric-free `stan_web_index.json` and `stan_ir_insights.json` artifacts
"""

import argparse
from pathlib import Path

from stan.ir.bm25 import StanBM25Index, load_corpus_tables
from stan.ir.evaluate import run_benchmarks
from stan.ir.export import export_portfolio_artifacts
from stan.paths import PROCESSED, ROOT

DEFAULT_EXPORT = ROOT / "data" / "export"


def _print_benchmarks(benchmarks):
    for key in ("short_3_5", "medium_5_12"):
        suite = benchmarks[key]
        print(f"\n{suite['label']} (n={suite['hybrid_phrase_bm25']['n_queries']}):")
        for variant, label in (
            ("legacy_unigram", "Legacy raw unigram BM25 "),
            ("slang_unigram", "Slang-normalized unigram"),
            ("hybrid_phrase_bm25", "Hybrid unigram + phrase "),
        ):
            m = suite[variant]
            print(
                f"  {label}: Hit@1={100 * m['hit@1']:5.1f}%  "
                f"Hit@5={100 * m['hit@5']:5.1f}%  "
                f"MRR@10={m['mrr@10']:.3f}  NDCG@10={m['ndcg@10']:.3f}"
            )
    golden = benchmarks["golden_stans"]
    gm = golden["hybrid_phrase_bm25"]
    print(
        f"\n{golden['label']} (n={gm['n_queries']}): "
        f"Hit@1={100 * gm['hit@1']:.1f}%  Hit@3={100 * gm['hit@3']:.1f}%  MRR@10={gm['mrr@10']:.3f}"
    )


def main():
    parser = argparse.ArgumentParser(
        prog="python -m stan.ir",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("evaluate", help="run synthetic and golden retrieval benchmarks")

    exp = sub.add_parser("export", help="export static JSON artifacts for the portfolio")
    exp.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_EXPORT,
        help="folder to write stan_web_index.json and stan_ir_insights.json",
    )
    exp.add_argument(
        "--include-full-lyrics",
        action="store_true",
        help="local-only dev flag; never commit full-lyrics artifacts to GitHub Pages",
    )

    args = parser.parse_args()
    if args.command == "evaluate":
        tables = load_corpus_tables(PROCESSED)
        index = StanBM25Index(
            tables["songs"], tables["lyrics"], tables["lines"], tables["words"]
        )
        print(
            f"Indexed {index.size} tracks ({len(index.vocab):,} canonical terms, "
            f"{len(index.bigrams):,} phrase bigrams)"
        )
        _print_benchmarks(run_benchmarks(index, tables["lines"]))
    elif args.command == "export":
        summary = export_portfolio_artifacts(
            args.output_dir,
            processed_dir=PROCESSED,
            include_full_lyrics=args.include_full_lyrics,
        )
        print(
            f"Wrote {summary['index_path']} "
            f"({summary['n_docs']} tracks, {summary['vocab_size']:,} terms, "
            f"{summary['bigram_count']:,} bigrams, "
            f"{summary['raw_kb']:.1f} KB raw / {summary['gzip_kb']:.1f} KB gzip)"
        )
        print(f"Wrote {summary['insights_path']}")
        print(f"Wrote {summary['sample_path']}")
        _print_benchmarks(summary["benchmarks"])


if __name__ == "__main__":
    main()
