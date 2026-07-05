#!/usr/bin/env python3
"""Full-page MediaWiki crawler for dontstarve.wiki.gg with SQLite + JSONL outputs."""

from __future__ import annotations

import argparse
import json
import random
import sqlite3
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from typing import Iterable

API_URL = "https://dontstarve.wiki.gg/api.php"


class RateLimiter:
    """Ensure a delay between API requests."""

    def __init__(self, min_delay: float, max_delay: float) -> None:
        if min_delay <= 0 or max_delay <= 0 or min_delay > max_delay:
            raise ValueError("Invalid delay range")
        self.min_delay = min_delay
        self.max_delay = max_delay
        self._last_ts: float | None = None

    def wait(self) -> None:
        if self._last_ts is None:
            self._last_ts = time.monotonic()
            return
        target_gap = random.uniform(self.min_delay, self.max_delay)
        elapsed = time.monotonic() - self._last_ts
        remaining = target_gap - elapsed
        if remaining > 0:
            time.sleep(remaining)
        self._last_ts = time.monotonic()


def api_get(
    params: dict[str, str],
    *,
    limiter: RateLimiter,
    user_agent: str,
    timeout: int = 30,
    retries: int = 3,
) -> dict:
    """Execute one MediaWiki API GET request with retries."""
    url = f"{API_URL}?{urllib.parse.urlencode(params)}"
    req = urllib.request.Request(url, headers={"User-Agent": user_agent}, method="GET")

    for attempt in range(1, retries + 1):
        limiter.wait()
        try:
            with urllib.request.urlopen(req, timeout=timeout) as response:
                if response.status != 200:
                    raise RuntimeError(f"HTTP {response.status} for URL: {url}")
                return json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as err:
            if err.code in (429, 500, 502, 503, 504) and attempt < retries:
                time.sleep(1.5 * attempt)
                continue
            raise
        except urllib.error.URLError:
            if attempt < retries:
                time.sleep(1.5 * attempt)
                continue
            raise

    raise RuntimeError("API request exhausted retries")


def init_db(conn: sqlite3.Connection) -> None:
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS raw_pages (
            pageid INTEGER PRIMARY KEY,
            title TEXT NOT NULL,
            categories TEXT,
            wikitext TEXT NOT NULL,
            revision_id INTEGER,
            size INTEGER,
            fetched_at TIMESTAMP,
            is_redirect BOOLEAN DEFAULT 0
        )
        """
    )
    conn.execute("CREATE INDEX IF NOT EXISTS idx_raw_pages_title ON raw_pages(title)")
    conn.commit()


def reset_db(conn: sqlite3.Connection) -> None:
    """Clear old and new raw tables before a fresh crawl."""
    conn.execute("DROP TABLE IF EXISTS page_raw")
    conn.execute("DROP TABLE IF EXISTS raw_pages")
    conn.commit()
    init_db(conn)


def already_fetched(conn: sqlite3.Connection, pageid: int) -> bool:
    row = conn.execute("SELECT 1 FROM raw_pages WHERE pageid = ? LIMIT 1", (pageid,)).fetchone()
    return row is not None


def save_page(conn: sqlite3.Connection, record: dict) -> None:
    conn.execute(
        """
        INSERT OR REPLACE INTO raw_pages (
            pageid,
            title,
            categories,
            wikitext,
            revision_id,
            size,
            fetched_at,
            is_redirect
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            record["pageid"],
            record["title"],
            json.dumps(record["categories"], ensure_ascii=False),
            record["wikitext"],
            record["revision_id"],
            record["size"],
            record["fetched_at"],
            record["is_redirect"],
        ),
    )
    conn.commit()


def iter_all_pages(*, limiter: RateLimiter, user_agent: str) -> Iterable[dict]:
    """Enumerate all non-redirect pages from namespace 0 via apcontinue."""
    apcontinue: str | None = None

    while True:
        params = {
            "action": "query",
            "list": "allpages",
            "apnamespace": "0",
            "apfilterredir": "nonredirects",
            "aplimit": "max",
            "format": "json",
            "formatversion": "2",
        }
        if apcontinue:
            params["apcontinue"] = apcontinue

        data = api_get(params, limiter=limiter, user_agent=user_agent)
        pages = data.get("query", {}).get("allpages", [])
        for page in pages:
            title = page.get("title")
            pageid = page.get("pageid")
            if title and isinstance(pageid, int):
                yield {"pageid": pageid, "title": title}

        apcontinue = data.get("continue", {}).get("apcontinue")
        if not apcontinue:
            break


def fetch_page_categories(
    title: str,
    *,
    limiter: RateLimiter,
    user_agent: str,
) -> list[str]:
    params = {
        "action": "query",
        "prop": "categories",
        "titles": title,
        "cllimit": "max",
        "redirects": "1",
        "format": "json",
        "formatversion": "2",
    }
    data = api_get(params, limiter=limiter, user_agent=user_agent)
    pages = data.get("query", {}).get("pages", [])
    if not pages:
        return []
    page = pages[0]
    categories = page.get("categories", [])
    return [cat["title"] for cat in categories if cat.get("title")]


def fetch_latest_revision(
    title: str,
    *,
    limiter: RateLimiter,
    user_agent: str,
) -> tuple[int | None, str, int | None, int | None, bool]:
    params = {
        "action": "query",
        "prop": "revisions",
        "titles": title,
        "rvprop": "ids|size|content",
        "rvslots": "main",
        "redirects": "1",
        "format": "json",
        "formatversion": "2",
    }
    data = api_get(params, limiter=limiter, user_agent=user_agent)
    pages = data.get("query", {}).get("pages", [])
    if not pages:
        return None, "", None, None, False

    page = pages[0]
    pageid = page.get("pageid")
    revisions = page.get("revisions", [])
    if not revisions:
        return pageid, "", None, None, bool(page.get("redirect", False))

    rev = revisions[0]
    content = rev.get("content")
    if content is None:
        content = rev.get("slots", {}).get("main", {}).get("content", "")

    return (
        pageid,
        content or "",
        rev.get("revid"),
        rev.get("size"),
        bool(page.get("redirect", False)),
    )


def export_jsonl(
    conn: sqlite3.Connection,
    stage3_path: str,
    sft_path: str,
    *,
    append: bool,
) -> tuple[int, int]:
    """Export stage-3 intermediate and stage-4 SFT datasets in JSONL format."""
    cursor = conn.execute(
        """
        SELECT pageid, title, categories, wikitext, revision_id, size, fetched_at, is_redirect
        FROM raw_pages
        ORDER BY pageid
        """
    )

    stage3_count = 0
    stage4_count = 0
    write_mode = "a" if append else "w"
    with open(stage3_path, write_mode, encoding="utf-8") as stage3_fp, open(
        sft_path, write_mode, encoding="utf-8"
    ) as sft_fp:
        for row in cursor:
            categories = json.loads(row[2]) if row[2] else []

            stage3_record = {
                "pageid": row[0],
                "title": row[1],
                "categories": categories,
                "wikitext": row[3],
                "revision_id": row[4],
                "size": row[5],
                "fetched_at": row[6],
                "is_redirect": bool(row[7]),
            }
            stage3_fp.write(json.dumps(stage3_record, ensure_ascii=False) + "\n")
            stage3_count += 1

            sft_record = {
                "id": f"dst-wiki-{row[0]}",
                "messages": [
                    {
                        "role": "user",
                        "content": f"请根据《{row[1]}》页面内容介绍该条目。",
                    },
                    {
                        "role": "assistant",
                        "content": row[3],
                    },
                ],
                "meta": {
                    "pageid": row[0],
                    "title": row[1],
                    "categories": categories,
                    "revision_id": row[4],
                },
            }
            sft_fp.write(json.dumps(sft_record, ensure_ascii=False) + "\n")
            stage4_count += 1

    return stage3_count, stage4_count


def crawl_all_pages(
    *,
    db_path: str,
    min_delay: float,
    max_delay: float,
    user_agent: str,
    reset_before_run: bool,
    limit: int | None,
    stage3_jsonl: str,
    stage4_jsonl: str,
    append_jsonl: bool,
) -> dict[str, int]:
    """Fetch all namespace-0 non-redirect pages and persist with resume support."""
    limiter = RateLimiter(min_delay=min_delay, max_delay=max_delay)
    conn = sqlite3.connect(db_path)

    if reset_before_run:
        reset_db(conn)
    else:
        init_db(conn)

    stats = {
        "processed": 0,
        "saved": 0,
        "skipped": 0,
        "errors": 0,
        "stage3_lines": 0,
        "stage4_lines": 0,
    }

    for page in iter_all_pages(limiter=limiter, user_agent=user_agent):
        if limit is not None and stats["processed"] >= limit:
            break

        stats["processed"] += 1
        pageid = page["pageid"]
        title = page["title"]

        if already_fetched(conn, pageid):
            stats["skipped"] += 1
            if stats["processed"] % 20 == 0:
                print(
                    f"progress: processed={stats['processed']}, "
                    f"saved={stats['saved']}, skipped={stats['skipped']}, errors={stats['errors']}"
                )
            continue

        try:
            categories = fetch_page_categories(title, limiter=limiter, user_agent=user_agent)
            (
                resolved_pageid,
                wikitext,
                revision_id,
                size,
                is_redirect,
            ) = fetch_latest_revision(title, limiter=limiter, user_agent=user_agent)

            record = {
                "pageid": resolved_pageid if isinstance(resolved_pageid, int) else pageid,
                "title": title,
                "categories": categories,
                "wikitext": wikitext,
                "revision_id": revision_id,
                "size": size,
                "fetched_at": datetime.now(timezone.utc).isoformat(),
                "is_redirect": is_redirect,
            }
            save_page(conn, record)
            stats["saved"] += 1

            if stats["processed"] % 20 == 0:
                print(
                    f"progress: processed={stats['processed']}, "
                    f"saved={stats['saved']}, skipped={stats['skipped']}, errors={stats['errors']}"
                )
        except (urllib.error.URLError, json.JSONDecodeError, RuntimeError) as err:
            stats["errors"] += 1
            print(f"Error fetching '{title}' (pageid={pageid}): {err}", file=sys.stderr)

    stage3_count, stage4_count = export_jsonl(
        conn,
        stage3_jsonl,
        stage4_jsonl,
        append=append_jsonl,
    )
    stats["stage3_lines"] = stage3_count
    stats["stage4_lines"] = stage4_count

    conn.close()
    return stats


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fetch full dontstarve.wiki.gg namespace-0 pages via allpages into SQLite"
    )
    parser.add_argument(
        "--db",
        default="dst_wiki_raw.sqlite3",
        help="SQLite path for raw output (default: dst_wiki_raw.sqlite3)",
    )
    parser.add_argument(
        "--reset-db",
        action="store_true",
        help="Drop old raw tables and recreate schema before crawling",
    )
    parser.add_argument(
        "--min-delay",
        type=float,
        default=0.3,
        help="Minimum delay between requests in seconds (default: 0.3)",
    )
    parser.add_argument(
        "--max-delay",
        type=float,
        default=0.5,
        help="Maximum delay between requests in seconds (default: 0.5)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional page limit for quick test runs",
    )
    parser.add_argument(
        "--stage3-jsonl",
        default="stage3_intermediate.jsonl",
        help="Path for stage-3 intermediate JSONL output",
    )
    parser.add_argument(
        "--stage4-jsonl",
        default="stage4_sft.jsonl",
        help="Path for stage-4 SFT JSONL output",
    )
    parser.add_argument(
        "--append-jsonl",
        action="store_true",
        help="Append stage JSONL outputs instead of overwriting",
    )
    parser.add_argument(
        "--contact",
        default="replace-with-email@example.com",
        help="Contact info included in User-Agent",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    if args.min_delay < 0.3 or args.max_delay < 0.3:
        print("Error: min/max delay must be at least 0.3 seconds", file=sys.stderr)
        return 1
    if args.min_delay > args.max_delay:
        print("Error: min-delay cannot be greater than max-delay", file=sys.stderr)
        return 1
    if "replace-with-email@example.com" in args.contact:
        print("Error: please set --contact to a real contact method for User-Agent", file=sys.stderr)
        return 1

    user_agent = (
        "DST-AIWiki-Crawler/2.0 "
        f"(purpose: full-page archival and SFT data prep; contact: {args.contact})"
    )

    try:
        stats = crawl_all_pages(
            db_path=args.db,
            min_delay=args.min_delay,
            max_delay=args.max_delay,
            user_agent=user_agent,
            reset_before_run=args.reset_db,
            limit=args.limit,
            stage3_jsonl=args.stage3_jsonl,
            stage4_jsonl=args.stage4_jsonl,
            append_jsonl=args.append_jsonl,
        )
    except urllib.error.URLError as err:
        print(f"Network error: {err}", file=sys.stderr)
        return 1
    except (json.JSONDecodeError, RuntimeError, ValueError, sqlite3.Error) as err:
        print(f"Request failed: {err}", file=sys.stderr)
        return 1

    print("\nDone.")
    print(f"Processed: {stats['processed']}")
    print(f"Saved: {stats['saved']}")
    print(f"Skipped (already fetched): {stats['skipped']}")
    print(f"Errors: {stats['errors']}")
    print(f"Stage3 JSONL lines: {stats['stage3_lines']}")
    print(f"Stage4 JSONL lines: {stats['stage4_lines']}")
    print(f"SQLite output: {args.db}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
