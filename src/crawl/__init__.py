"""Data crawlers. One module per source.

Each module exposes `fetch(as_of=None, offline=False)` and an
`if __name__ == "__main__"` block. ALL network I/O goes through
``src.common.http`` (cached, polite, resilient). ``run_crawl`` orchestrates them
with per-source try/except so one failure never stops the others.
"""
