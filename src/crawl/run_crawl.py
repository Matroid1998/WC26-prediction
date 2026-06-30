"""Run all crawlers in dependency order.

- ``fetch_results`` (martj42) is the MANDATORY backbone: if it fails, the run fails.
- Everything else (wc2026 structure enrichment, coaches, UCL finalists,
  Transfermarkt) is best-effort: failures are caught, logged, and the pipeline
  continues with imputed values downstream.

Usage:
    py -m src.crawl.run_crawl [--offline] [--as-of YYYY-MM-DD]
"""
from __future__ import annotations

import argparse
import sys
import traceback

from . import (fetch_results, fetch_wc2026, fetch_coaches, fetch_ucl_finals,
               fetch_transfermarkt, fetch_wc_squads, fetch_ucl_qf, fetch_uefa_coef)

# (name, module, mandatory)
CRAWLERS = [
    ("results", fetch_results, True),
    ("wc2026", fetch_wc2026, True),       # reads the verified local fixture; wiki part is best-effort inside
    ("coaches", fetch_coaches, False),
    ("ucl_finals", fetch_ucl_finals, False),
    ("wc_squads", fetch_wc_squads, False),     # round 2 (p-1-03/p-1-04)
    ("ucl_qf", fetch_ucl_qf, False),           # round 2 (p-1-04)
    ("uefa_coef", fetch_uefa_coef, False),     # round 3 (p-2-02)
    ("transfermarkt", fetch_transfermarkt, False),
]


def run(as_of: str | None = None, offline: bool = False,
        force_results: bool = False) -> dict:
    """Run every crawler; return {name: 'ok'|'failed: <err>'}.

    ``force_results`` re-fetches ONLY the martj42 results backbone from the
    network (LIVE refresh so freshly-played WC matches are ingested); the fragile
    best-effort sources stay on their cache to avoid needless hammering. After a
    forced refresh, ``offline`` reproduces everything from the refreshed cache.
    """
    status: dict[str, str] = {}
    for name, mod, mandatory in CRAWLERS:
        try:
            if name == "results" and force_results and not offline:
                mod.fetch(as_of=as_of, offline=offline, force=True)
            else:
                mod.fetch(as_of=as_of, offline=offline)
            status[name] = "ok"
        except Exception as exc:
            status[name] = f"failed: {exc!r}"
            if mandatory:
                print(f"[run_crawl] MANDATORY source '{name}' failed — aborting", file=sys.stderr)
                traceback.print_exc()
                raise
            print(f"[run_crawl] best-effort source '{name}' failed ({exc!r}) — continuing with imputation")
    print(f"[run_crawl] done: {status}")
    return status


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Run all crawlers (results mandatory, rest best-effort)")
    ap.add_argument("--offline", action="store_true", help="serve only from cache")
    ap.add_argument("--force", action="store_true",
                    help="LIVE refresh: re-fetch the martj42 results backbone from network")
    ap.add_argument("--as-of", default=None, help="optional cutoff passed to crawlers")
    args = ap.parse_args()
    run(as_of=args.as_of, offline=args.offline, force_results=args.force)
