#!/usr/bin/env python3
"""
import-obsidian-fast.py — Optimized variant of import-obsidian.py.

Same parsing + chunking semantics as the original, with three performance patches:
  1. Module-level requests.Session() so TCP/TLS handshake happens once, not per call
  2. ThreadPoolExecutor for LLM-distillation calls during chunking (5-way parallel)
  3. Batched embeddings (OpenAI input[] array, up to 100 per call) and batched
     Supabase inserts (array POST body, up to 100 rows per call)

On a 237-note vault with 49 long sections, this drops wall time from ~110 min
to ~5 min. The sequential original is still preserved at ./import-obsidian.py;
use this variant when you value throughput and trust the batching pipeline.

Usage: identical to the original.
  python import-obsidian-fast.py /path/to/vault [--dry-run] [--verbose] [--no-llm] [...]
"""

import argparse
import hashlib
import json
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

try:
    import frontmatter
except ImportError:
    print("Missing dependency: python-frontmatter")
    print("Run: pip install -r requirements.txt")
    sys.exit(1)

try:
    import requests
except ImportError:
    print("Missing dependency: requests")
    print("Run: pip install -r requirements.txt")
    sys.exit(1)


# ── Config ───────────────────────────────────────────────────────────────────

ALWAYS_SKIP = {".obsidian", ".trash", ".git", "node_modules"}
DEFAULT_MIN_WORDS = 50
WHOLE_NOTE_THRESHOLD = 500
LLM_CHUNK_THRESHOLD = 1000

EMBEDDING_MODEL = "openai/text-embedding-3-small"
EMBEDDING_DIMS = 1536
LLM_MODEL = "openai/gpt-4o-mini"

MAX_RETRIES = 3
RETRY_BACKOFF = 2

# Batch sizes for the new fast-path
LLM_PARALLEL_WORKERS = 5       # concurrent chunk_note calls (each may do 1+ LLM requests)
EMBED_BATCH_SIZE = 100         # text-embedding-3-small allows up to 2048; 100 is safe
INSERT_BATCH_SIZE = 100        # Supabase PostgREST bulk insert size

# Single shared session — HTTPS connection + TLS handshake is reused across calls
SESSION = requests.Session()


# ── Secret detection (unchanged from original) ──────────────────────────────

SECRET_PATTERNS = [
    ("OpenAI/OpenRouter API key", re.compile(r'sk-(?:or-v1-|proj-|live-)?[a-zA-Z0-9]{20,}')),
    ("JWT token", re.compile(r'eyJ[a-zA-Z0-9_-]{20,}\.[a-zA-Z0-9_-]{20,}')),
    ("GitHub token", re.compile(r'gh[ps]_[a-zA-Z0-9]{36,}')),
    ("GitHub OAuth token", re.compile(r'gho_[a-zA-Z0-9]{36,}')),
    ("AWS access key", re.compile(r'AKIA[0-9A-Z]{16}')),
    ("Supabase key", re.compile(r'sbp_[a-zA-Z0-9]{20,}')),
    ("Private key block", re.compile(r'-----BEGIN [A-Z ]+ PRIVATE KEY-----')),
    ("Generic secret assignment", re.compile(
        r'(?:password|secret|token|api_key|apikey|api_secret|access_token|auth_token)'
        r'\s*[=:]\s*["\']?[a-zA-Z0-9_\-/.]{16,}',
        re.IGNORECASE,
    )),
    ("Connection string with credentials", re.compile(
        r'(?:postgres|mysql|mongodb|redis)://[^:]+:[^@]+@',
        re.IGNORECASE,
    )),
]


def scan_for_secrets(text: str) -> str | None:
    for label, pattern in SECRET_PATTERNS:
        if pattern.search(text):
            return label
    return None


SUMMARIZATION_PROMPT = """You are extracting atomic thoughts from an Obsidian note section.

Given the following section from a note titled "{title}", distill it into 1-3 standalone thoughts.
Each thought must make sense to someone with ZERO prior context — not compressed notes, but full
standalone statements.

Rules:
- Each thought should capture ONE distinct idea, fact, or insight
- Include relevant context (who, what, when) so the thought stands alone
- Keep each thought under 300 words
- Return valid JSON: {{"thoughts": ["thought 1 text", "thought 2 text"]}}

Section content:
{content}"""


# ── Obsidian parsing (unchanged) ────────────────────────────────────────────

WIKILINK_RE = re.compile(r'\[\[([^\]|#]+?)(?:\|[^\]]+)?\]\]')
INLINE_TAG_RE = re.compile(r'(?<!\w)#([A-Za-z0-9_/-]+)')
_CODE_FENCE_RE = re.compile(r'```[\s\S]*?```')
_INLINE_CODE_RE = re.compile(r'`[^`]+`')
_HTML_COMMENT_RE = re.compile(r'<!--[\s\S]*?-->')
_HTML_TAG_RE = re.compile(r'<[^>]+>')


def _strip_non_tag_regions(text: str) -> str:
    text = _CODE_FENCE_RE.sub('', text)
    text = _INLINE_CODE_RE.sub('', text)
    text = _HTML_COMMENT_RE.sub('', text)
    text = _HTML_TAG_RE.sub('', text)
    return text


def iter_notes(vault_root: Path, skip_folders: set):
    all_skip = ALWAYS_SKIP | skip_folders
    for root, dirs, files in os.walk(vault_root):
        dirs[:] = [d for d in dirs if d not in all_skip and not d.startswith('.')]
        for fname in sorted(files):
            if not fname.endswith('.md'):
                continue
            full = Path(root) / fname
            rel = full.relative_to(vault_root)
            folder = str(rel.parent) if str(rel.parent) != '.' else ''
            title = fname[:-3]
            yield full, str(rel), folder, title


def parse_note(path: Path):
    try:
        post = frontmatter.load(str(path))
        meta = dict(post.metadata)
        body = post.content
    except Exception:
        meta = {}
        try:
            body = path.read_text(errors='replace')
        except Exception:
            body = ''

    wikilinks = WIKILINK_RE.findall(body)
    for v in meta.values():
        if isinstance(v, str):
            wikilinks += WIKILINK_RE.findall(v)
        elif isinstance(v, list):
            for item in v:
                if isinstance(item, str):
                    wikilinks += WIKILINK_RE.findall(item)
    wikilinks = list(dict.fromkeys(w.strip() for w in wikilinks))

    clean_body = _strip_non_tag_regions(body)
    inline_tags = list(dict.fromkeys(INLINE_TAG_RE.findall(clean_body)))

    return meta, body, wikilinks, inline_tags


def extract_date(meta: dict, path: Path) -> str:
    for key in ('date', 'created', 'created_at', 'date_created'):
        val = meta.get(key)
        if val:
            if isinstance(val, datetime):
                return val.strftime('%Y-%m-%d')
            s = str(val).strip()[:10]
            if re.match(r'^\d{4}-\d{2}-\d{2}$', s):
                return s
    try:
        mtime = path.stat().st_mtime
        return datetime.fromtimestamp(mtime, tz=timezone.utc).strftime('%Y-%m-%d')
    except Exception:
        return datetime.now(tz=timezone.utc).strftime('%Y-%m-%d')


def word_count(text: str) -> int:
    return len(text.split())


# ── Chunking ─────────────────────────────────────────────────────────────────

def chunk_by_headings(body: str, title: str) -> list[dict]:
    parts = re.split(r'^(#{1,6}\s+.+)$', body, flags=re.MULTILINE)
    chunks = []
    current_section = title
    current_content = []

    for part in parts:
        heading_match = re.match(r'^#{1,6}\s+(.+)$', part.strip())
        if heading_match:
            text = '\n'.join(current_content).strip()
            if text and word_count(text) > 10:
                chunks.append({'section': current_section, 'content': text})
            current_section = heading_match.group(1).strip()
            current_content = []
        else:
            current_content.append(part)

    text = '\n'.join(current_content).strip()
    if text and word_count(text) > 10:
        chunks.append({'section': current_section, 'content': text})

    return chunks


def chunk_note(note: dict, use_llm: bool, openrouter_key: str,
               verbose: bool = False) -> list[dict]:
    body = note['body']
    title = note['title']
    wc = word_count(body)

    if wc <= WHOLE_NOTE_THRESHOLD:
        return [{'content': body.strip(), 'section': None, 'was_llm_chunked': False}]

    chunks = chunk_by_headings(body, title)

    if len(chunks) <= 1:
        return [{'content': body.strip(), 'section': None, 'was_llm_chunked': False}]

    results = []
    for chunk in chunks:
        if word_count(chunk['content']) > LLM_CHUNK_THRESHOLD and use_llm and openrouter_key:
            if verbose:
                print(f"    LLM chunking section: {chunk['section']} "
                      f"({word_count(chunk['content'])} words)",
                      flush=True)
            llm_thoughts = llm_distill(title, chunk['content'], openrouter_key)
            for thought in llm_thoughts:
                results.append({
                    'content': thought,
                    'section': chunk['section'],
                    'was_llm_chunked': True,
                })
        else:
            results.append({
                'content': chunk['content'],
                'section': chunk['section'],
                'was_llm_chunked': False,
            })

    return results


def llm_distill(title: str, content: str, api_key: str) -> list[str]:
    if len(content) > 8000:
        content = content[:8000] + "\n[... truncated]"

    prompt = SUMMARIZATION_PROMPT.format(title=title, content=content)

    for attempt in range(MAX_RETRIES):
        try:
            resp = SESSION.post(
                "https://openrouter.ai/api/v1/chat/completions",
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": LLM_MODEL,
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": 0.3,
                    "response_format": {"type": "json_object"},
                },
                timeout=60,
            )
            resp.raise_for_status()
            data = resp.json()
            text = data["choices"][0]["message"]["content"]
            parsed = json.loads(text)
            thoughts = parsed.get("thoughts", [])
            if thoughts and isinstance(thoughts, list):
                return [t for t in thoughts if isinstance(t, str) and t.strip()]
        except (requests.RequestException, json.JSONDecodeError, KeyError) as e:
            if attempt < MAX_RETRIES - 1:
                wait = RETRY_BACKOFF * (2 ** attempt)
                print(f"    LLM retry in {wait}s: {e}", flush=True)
                time.sleep(wait)
            else:
                print(f"    LLM failed after {MAX_RETRIES} attempts, using raw content",
                      flush=True)

    return [content.strip()]


# ── Batched Embeddings ──────────────────────────────────────────────────────

def batch_embed(texts: list[str], api_key: str) -> list[list[float] | None]:
    """Embed a batch of texts in one call. Returns list aligned with input order.

    On failure, retries the whole batch. Final failure returns None for every
    item so the caller can treat them as embed_failures.
    """
    # Respect 8192-token limit per item; the tokenizer in-service handles the exact cut.
    # Empirically, 8000 chars is a safe under-approximation for English text.
    inputs = [t[:8000] for t in texts]

    for attempt in range(MAX_RETRIES):
        try:
            resp = SESSION.post(
                "https://openrouter.ai/api/v1/embeddings",
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                },
                json={"model": EMBEDDING_MODEL, "input": inputs},
                timeout=120,
            )
            resp.raise_for_status()
            data = resp.json()
            # OpenAI returns embeddings with an index field for each input
            items = sorted(data["data"], key=lambda x: x["index"])
            return [item["embedding"] for item in items]
        except (requests.RequestException, KeyError, IndexError) as e:
            status = getattr(getattr(e, 'response', None), 'status_code', None)
            if attempt < MAX_RETRIES - 1:
                wait = RETRY_BACKOFF * (2 ** attempt)
                if status == 429:
                    retry_after = getattr(e, 'response', None)
                    retry_after = int(retry_after.headers.get('Retry-After', wait)) if retry_after else wait
                    print(f"  Rate limited (embeddings). Retrying in {retry_after}s", flush=True)
                    time.sleep(retry_after)
                else:
                    print(f"  Embedding batch retry in {wait}s: {e}", flush=True)
                    time.sleep(wait)
            else:
                print(f"  Embedding batch failed after {MAX_RETRIES}: {e}", flush=True)
                return [None] * len(texts)
    return [None] * len(texts)


# ── Batched Inserts ──────────────────────────────────────────────────────────

def batch_insert(thoughts: list[dict], supabase_url: str, supabase_key: str) -> dict:
    """Bulk-insert a batch. Returns {'inserted': N, 'duplicates': N, 'failed': N}.

    PostgREST accepts array payloads natively — one HTTP request, one transaction.
    Fingerprint conflicts are merged via Prefer: resolution=merge-duplicates so
    running twice is idempotent without manual dedup.
    """
    payload = []
    for t in thoughts:
        row = {"content": t["content"], "metadata": t["metadata"]}
        if t.get("embedding"):
            row["embedding"] = t["embedding"]
        if t.get("created_at"):
            row["created_at"] = t["created_at"]
        if t.get("fingerprint"):
            row["content_fingerprint"] = t["fingerprint"]
        payload.append(row)

    headers = {
        "apikey": supabase_key,
        "Authorization": f"Bearer {supabase_key}",
        "Content-Type": "application/json",
        "Prefer": "return=minimal,resolution=merge-duplicates",
    }

    for attempt in range(MAX_RETRIES):
        try:
            resp = SESSION.post(
                f"{supabase_url}/rest/v1/thoughts",
                headers=headers,
                json=payload,
                timeout=60,
            )
            resp.raise_for_status()
            # With merge-duplicates, PostgREST does not tell us how many rows were
            # inserts vs. merges. Treat all as "inserted" — duplicates show up as a
            # no-op update but consume an API row. For our clean-slate run this
            # is accurate; for resumption it's a slight over-count.
            return {"inserted": len(payload), "duplicates": 0, "failed": 0}
        except requests.RequestException as e:
            status = getattr(e.response, 'status_code', None) if hasattr(e, 'response') else None
            if attempt < MAX_RETRIES - 1 and status in (429, 500, 502, 503, 504):
                wait = RETRY_BACKOFF * (2 ** attempt)
                print(f"  Supabase retry in {wait}s (status {status})", flush=True)
                time.sleep(wait)
                continue
            body = ""
            try:
                body = e.response.text[:200] if hasattr(e, 'response') and e.response else ""
            except Exception:
                pass
            print(f"  Batch insert failed (status {status}): {e} {body}", flush=True)
            return {"inserted": 0, "duplicates": 0, "failed": len(payload)}
    return {"inserted": 0, "duplicates": 0, "failed": len(payload)}


# ── Sync log ─────────────────────────────────────────────────────────────────

SYNC_LOG_FILE = "obsidian-sync-log.json"


def load_sync_log(recipe_dir: Path) -> dict:
    log_path = recipe_dir / SYNC_LOG_FILE
    if log_path.exists():
        try:
            return json.loads(log_path.read_text())
        except Exception:
            pass
    return {"vault_path": "", "last_run": "", "notes": {}}


def save_sync_log(recipe_dir: Path, log: dict):
    log_path = recipe_dir / SYNC_LOG_FILE
    log_path.write_text(json.dumps(log, indent=2))


def content_hash(body: str) -> str:
    return hashlib.sha256(body.encode()).hexdigest()[:16]


def content_fingerprint(text: str) -> str:
    normalized = re.sub(r'\s+', ' ', text.strip().lower())
    return hashlib.sha256(normalized.encode()).hexdigest()


# ── Main pipeline ────────────────────────────────────────────────────────────

def main():
    sys.stdout.reconfigure(line_buffering=True)

    parser = argparse.ArgumentParser(
        description="Fast variant of Obsidian vault import (Session + parallel + batch)."
    )
    parser.add_argument("vault_path")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--min-words", type=int, default=DEFAULT_MIN_WORDS)
    parser.add_argument("--skip-folders", type=str, default="")
    parser.add_argument("--after", type=str, default="")
    parser.add_argument("--no-llm", action="store_true")
    parser.add_argument("--no-embed", action="store_true")
    parser.add_argument("--no-secret-scan", action="store_true")
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--llm-workers", type=int, default=LLM_PARALLEL_WORKERS)
    args = parser.parse_args()

    vault_root = Path(args.vault_path).expanduser().resolve()
    if not vault_root.is_dir():
        print(f"Error: vault not found at {vault_root}", file=sys.stderr)
        sys.exit(1)
    if not (vault_root / ".obsidian").is_dir():
        print(f"Warning: {vault_root} doesn't have a .obsidian/ folder", file=sys.stderr)

    env_file = Path(__file__).parent / ".env"
    if env_file.exists():
        for line in env_file.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith('#') and '=' in line:
                key, _, value = line.partition('=')
                value = value.strip().strip('"').strip("'")
                os.environ.setdefault(key.strip(), value)

    supabase_url = os.environ.get("SUPABASE_URL", "")
    supabase_key = os.environ.get("SUPABASE_SERVICE_ROLE_KEY", "")
    openrouter_key = os.environ.get("OPENROUTER_API_KEY", "")

    if not args.dry_run:
        if not supabase_url or not supabase_key:
            print("Error: SUPABASE_URL and SUPABASE_SERVICE_ROLE_KEY required", file=sys.stderr)
            sys.exit(1)
        if not openrouter_key and not args.no_embed:
            print("Error: OPENROUTER_API_KEY required", file=sys.stderr)
            sys.exit(1)

    use_llm = not args.no_llm and bool(openrouter_key)

    # Preflight
    if not args.dry_run:
        print("Preflight check...", flush=True)
        try:
            resp = SESSION.get(
                f"{supabase_url}/rest/v1/thoughts?limit=1",
                headers={"apikey": supabase_key, "Authorization": f"Bearer {supabase_key}"},
                timeout=10,
            )
            if resp.status_code == 404:
                print("Error: 'thoughts' table not found", file=sys.stderr)
                sys.exit(1)
            resp.raise_for_status()
        except requests.RequestException as e:
            print(f"Error: Supabase unreachable: {e}", file=sys.stderr)
            sys.exit(1)

        if not args.no_embed:
            test = batch_embed(["preflight check"], openrouter_key)
            if not test or not test[0]:
                print("Error: embedding preflight failed", file=sys.stderr)
                sys.exit(1)

        print("  Supabase and OpenRouter connections verified.", flush=True)
        print()

    skip_folders = set()
    if args.skip_folders:
        skip_folders = {f.strip() for f in args.skip_folders.split(",") if f.strip()}

    after_ts = 0.0
    if args.after:
        try:
            after_ts = datetime.strptime(args.after, "%Y-%m-%d").replace(
                tzinfo=timezone.utc
            ).timestamp()
        except ValueError:
            print(f"Error: invalid date '{args.after}'", file=sys.stderr)
            sys.exit(1)

    recipe_dir = Path(__file__).parent
    sync_log = load_sync_log(recipe_dir)

    print(f"Vault:    {vault_root}")
    print(f"Mode:     {'DRY RUN' if args.dry_run else 'LIVE IMPORT (fast)'}")
    print(f"Chunking: {'hybrid (headings + LLM fallback)' if use_llm else 'headings only'}")
    print(f"Workers:  {args.llm_workers} LLM / batches of {EMBED_BATCH_SIZE} embed / {INSERT_BATCH_SIZE} insert")
    print()

    # Scan + parse
    print("Scanning vault...", flush=True)
    notes = []
    parse_errors = 0
    for full_path, rel_path, folder, title in iter_notes(vault_root, skip_folders):
        try:
            meta, body, wikilinks, inline_tags = parse_note(full_path)
        except Exception as e:
            parse_errors += 1
            if parse_errors <= 5:
                print(f"  Parse error: {rel_path}: {e}", flush=True)
            continue

        raw_tags = meta.get('tags', [])
        if isinstance(raw_tags, str):
            raw_tags = [raw_tags]
        tags = [str(t) for t in (raw_tags or [])]
        all_tags = list(dict.fromkeys(tags + inline_tags))

        try:
            mtime = full_path.stat().st_mtime
        except Exception:
            mtime = 0.0

        notes.append({
            'title': title, 'path': rel_path, 'folder': folder, 'body': body,
            'tags': all_tags, 'wikilinks': wikilinks, 'meta': meta,
            'mtime': mtime, 'full_path': full_path,
        })

    print(f"  Found {len(notes)} notes ({parse_errors} parse errors)", flush=True)

    # Filter
    filtered = []
    skip_reasons = {"short": 0, "duplicate": 0, "date_filter": 0, "template": 0}
    for note in notes:
        if word_count(note['body']) < args.min_words:
            skip_reasons["short"] += 1
            continue
        c_hash = content_hash(note['body'])
        existing = sync_log.get("notes", {}).get(note['path'])
        if existing and existing.get("content_hash") == c_hash:
            skip_reasons["duplicate"] += 1
            continue
        if after_ts and note['mtime'] < after_ts:
            skip_reasons["date_filter"] += 1
            continue
        if "templates" in note['folder'].lower():
            skip_reasons["template"] += 1
            continue
        note['_hash'] = c_hash
        filtered.append(note)

    if args.limit and args.limit > 0:
        filtered = filtered[:args.limit]

    print(f"  After filtering: {len(filtered)} notes to import", flush=True)
    for reason, count in skip_reasons.items():
        if count:
            print(f"    Skipped ({reason}): {count}")
    print()

    if not filtered:
        print("Nothing to import.")
        return

    # ── Chunking with parallel LLM ───────────────────────────────────────────

    print(f"Chunking notes into thoughts (up to {args.llm_workers} LLM calls in parallel)...",
          flush=True)
    chunk_start = time.time()

    # chunk_note is thread-safe (no shared state), so we run it concurrently.
    # ThreadPoolExecutor.map preserves input order, which we rely on below.
    def _chunk(note):
        return chunk_note(note, use_llm, openrouter_key, verbose=args.verbose)

    with ThreadPoolExecutor(max_workers=args.llm_workers) as pool:
        chunks_per_note = list(pool.map(_chunk, filtered))

    all_thoughts = []
    for note, chunks in zip(filtered, chunks_per_note):
        note_date = extract_date(note['meta'], note['full_path'])
        for chunk in chunks:
            section_part = f" > {chunk['section']}" if chunk['section'] else ""
            content = f"[Obsidian: {note['title']} | {note['folder']}{section_part}] {chunk['content']}"
            thought = {
                'content': content,
                'fingerprint': content_fingerprint(content),
                'metadata': {
                    'source': 'obsidian',
                    'title': note['title'],
                    'folder': note['folder'],
                    'tags': note['tags'],
                    'date': note_date,
                    'wikilinks': note['wikilinks'],
                },
                'note_path': note['path'],
                'note_hash': note['_hash'],
                'created_at': f"{note_date}T00:00:00Z",
            }
            if chunk['section']:
                thought['metadata']['section'] = chunk['section']
            all_thoughts.append(thought)

    chunk_elapsed = time.time() - chunk_start
    print(f"  Generated {len(all_thoughts)} thoughts from {len(filtered)} notes "
          f"(avg {len(all_thoughts) / max(len(filtered), 1):.1f}/note)",
          flush=True)
    print(f"  Chunking took {chunk_elapsed:.1f}s", flush=True)
    print()

    # Secret scan before anything leaves the machine
    secrets_skipped = 0
    clean_thoughts = []
    if not args.no_secret_scan:
        for t in all_thoughts:
            secret = scan_for_secrets(t['content'])
            if secret:
                secrets_skipped += 1
                title = t['metadata'].get('title', '?')
                section = t['metadata'].get('section', '')
                location = f"{title} > {section}" if section else title
                print(f"  SKIPPED (secret detected): {location} — {secret}", flush=True)
            else:
                clean_thoughts.append(t)
    else:
        clean_thoughts = list(all_thoughts)

    if args.dry_run:
        print()
        print("=== DRY RUN COMPLETE ===")
        print(f"Would import {len(clean_thoughts)} thoughts from {len(filtered)} notes")
        if secrets_skipped:
            print(f"Would skip {secrets_skipped} thoughts containing potential secrets")
        return

    if not clean_thoughts:
        print("No thoughts to insert after filtering.")
        return

    # ── Batched embeddings ────────────────────────────────────────────────────

    if not args.no_embed:
        print(f"Embedding {len(clean_thoughts)} thoughts in batches of {EMBED_BATCH_SIZE}...",
              flush=True)
        embed_start = time.time()
        embed_failures = 0
        for i in range(0, len(clean_thoughts), EMBED_BATCH_SIZE):
            batch = clean_thoughts[i:i + EMBED_BATCH_SIZE]
            texts = [t['content'] for t in batch]
            embeddings = batch_embed(texts, openrouter_key)
            for t, emb in zip(batch, embeddings):
                t['embedding'] = emb
                if emb is None:
                    embed_failures += 1
            done = min(i + EMBED_BATCH_SIZE, len(clean_thoughts))
            print(f"  Embedded {done}/{len(clean_thoughts)}", flush=True)
        embed_elapsed = time.time() - embed_start
        print(f"  Embedding took {embed_elapsed:.1f}s "
              f"({embed_failures} failures)", flush=True)
    else:
        embed_failures = 0
    print()

    # ── Batched inserts ───────────────────────────────────────────────────────

    print(f"Inserting {len(clean_thoughts)} thoughts in batches of {INSERT_BATCH_SIZE}...",
          flush=True)
    insert_start = time.time()
    total_inserted = 0
    total_failed = 0
    successful_paths = {}

    for i in range(0, len(clean_thoughts), INSERT_BATCH_SIZE):
        batch = clean_thoughts[i:i + INSERT_BATCH_SIZE]
        result = batch_insert(batch, supabase_url, supabase_key)
        total_inserted += result['inserted']
        total_failed += result['failed']

        # Track note paths on success so sync log can be updated
        if result['inserted'] > 0:
            for t in batch:
                successful_paths.setdefault(
                    t['note_path'],
                    datetime.now(tz=timezone.utc).isoformat(),
                )

        done = min(i + INSERT_BATCH_SIZE, len(clean_thoughts))
        print(f"  Inserted {done}/{len(clean_thoughts)} "
              f"(ok: {total_inserted}, failed: {total_failed})", flush=True)

    insert_elapsed = time.time() - insert_start
    print(f"  Inserting took {insert_elapsed:.1f}s", flush=True)
    print()
    print(f"=== IMPORT COMPLETE ===")
    print(f"  Thoughts inserted:  {total_inserted}")
    if secrets_skipped:
        print(f"  Secrets skipped:    {secrets_skipped}")
    if embed_failures:
        print(f"  Embed failures:     {embed_failures}")
    if total_failed:
        print(f"  Insert failures:    {total_failed}")
    print(f"  Total elapsed:      {chunk_elapsed + (embed_elapsed if not args.no_embed else 0) + insert_elapsed:.1f}s")

    # Sync log
    sync_log["vault_path"] = str(vault_root)
    sync_log["last_run"] = datetime.now(tz=timezone.utc).isoformat()
    notes_log = sync_log.setdefault("notes", {})
    for note in filtered:
        if note['path'] not in successful_paths:
            continue
        note_thoughts = [t for t in clean_thoughts if t['note_path'] == note['path']]
        notes_log[note['path']] = {
            "content_hash": note['_hash'],
            "thoughts_created": len(note_thoughts),
            "imported_at": successful_paths[note['path']],
        }
    save_sync_log(recipe_dir, sync_log)
    print(f"  Sync log saved ({len(notes_log)} notes tracked)")


if __name__ == '__main__':
    main()
