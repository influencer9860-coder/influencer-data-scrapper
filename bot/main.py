from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, HTTPServer
from importlib import import_module
import io
import logging
import os
import re
import threading
import time
from datetime import datetime
from zoneinfo import ZoneInfo

import httpx
from dotenv import load_dotenv
from PIL import Image
from supabase import create_client
from telegram import Update
from telegram.constants import ChatType
from telegram.error import BadRequest, NetworkError, RetryAfter, TimedOut
from telegram.ext import Application, CommandHandler, ContextTypes, MessageHandler, filters
from telegram.request import HTTPXRequest

load_dotenv()

_ocr = import_module("bot.ocr_core (1)")
OCR_THREADS = _ocr.OCR_THREADS
OCR_WORKERS = _ocr.OCR_WORKERS
get_engine = _ocr.get_engine
ocr_task = _ocr.ocr_task

# -----------------------------------------------------------------------------
# LOGGING CONFIGURATION
# -----------------------------------------------------------------------------
logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO").upper(),
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)
logging.getLogger("hpack").setLevel(logging.WARNING)
log = logging.getLogger("creator-bot")

SUPABASE_URL = os.getenv("SUPABASE_URL", "").strip()
SUPABASE_KEY = os.getenv("SUPABASE_KEY", "").strip()
BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()

DAILY_TARGET = int(os.getenv("DAILY_TARGET", "50"))
MAX_IMAGE_MB = int(os.getenv("MAX_IMAGE_MB", "15"))
ADMIN_ID = int(os.getenv("AUTHORIZED_USER_ID", "0"))

# Hardware & Concurrency Settings
IO_EXTRA_WORKERS = 2
PROGRESS_EVERY = float(os.getenv("PROGRESS_EVERY", "2.0"))
BATCH_IDLE_SECS = float(os.getenv("BATCH_IDLE_SECS", "2.5"))
BATCH_CHUNK_SIZE = int(os.getenv("BATCH_CHUNK_SIZE", "25"))  # Safe execution window

DB_MAX_CONCURRENCY = max(1, int(os.getenv("DB_MAX_CONCURRENCY", "1")))
DB_RETRIES = max(1, int(os.getenv("DB_RETRIES", "5")))

try:
    TZ = ZoneInfo(os.getenv("TIMEZONE", "Asia/Kolkata"))
except Exception as exc:
    raise SystemExit(f"Invalid TIMEZONE: {exc}")

if not all([SUPABASE_URL, SUPABASE_KEY, BOT_TOKEN]) or ADMIN_ID <= 0:
    raise SystemExit("Missing required .env settings: SUPABASE_URL, SUPABASE_KEY, TELEGRAM_BOT_TOKEN, AUTHORIZED_USER_ID")

# -----------------------------------------------------------------------------
# THREAD-SAFE SUPABASE CONNECTION
# -----------------------------------------------------------------------------
log.info("Connecting to Supabase at %s", SUPABASE_URL)
_db_local = threading.local()
_db_generation = 0
_db_gen_lock = threading.Lock()


def _bump_db_generation() -> None:
    global _db_generation
    with _db_gen_lock:
        _db_generation += 1


def get_db():
    client = getattr(_db_local, "client", None)
    if client is None or getattr(_db_local, "gen", -1) != _db_generation:
        client = create_client(SUPABASE_URL, SUPABASE_KEY)
        _db_local.client = client
        _db_local.gen = _db_generation
    return client


class _DBProxy:
    def __getattr__(self, name):
        return getattr(get_db(), name)


db = _DBProxy()
get_db()

_db_sem: asyncio.Semaphore | None = None


def _get_db_sem() -> asyncio.Semaphore:
    global _db_sem
    if _db_sem is None:
        _db_sem = asyncio.Semaphore(DB_MAX_CONCURRENCY)
    return _db_sem


def _is_transient_db_error(exc: Exception) -> bool:
    if isinstance(exc, (httpx.TransportError, httpx.TimeoutException)):
        return True
    text = str(exc).lower()
    markers = (
        "json could not be generated", "bad request", "<html", "502", "503", "504",
        "gateway", "timed out", "timeout", "connection", "reset by peer", "remote protocol",
        "server disconnected", "temporarily unavailable",
    )
    return any(m in text for m in markers)


async def run_db(fn):
    last_exc: Exception | None = None
    for attempt in range(DB_RETRIES):
        try:
            async with _get_db_sem():
                return await asyncio.to_thread(fn)
        except Exception as exc:
            last_exc = exc
            if attempt < DB_RETRIES - 1 and _is_transient_db_error(exc):
                log.warning("[DB RETRY %d/%d] Transient issue: %s", attempt + 1, DB_RETRIES, str(exc)[:200])
                _bump_db_generation()
                await asyncio.sleep(0.4 * (attempt + 1))
                continue
            raise
    raise last_exc


# -----------------------------------------------------------------------------
# RAPIDOCR ENGINE INITIALIZER & WARMUP
# -----------------------------------------------------------------------------
OCR_POOL = ThreadPoolExecutor(max_workers=OCR_WORKERS, thread_name_prefix="ocr", initializer=get_engine)


def _warmup_task(barrier: threading.Barrier):
    try:
        img = Image.new("RGB", (320, 320), "white")
        buf = io.BytesIO()
        img.save(buf, format="JPEG")
        get_engine()(buf.getvalue())
    except Exception:
        log.debug("Warm-up OCR failed (non-fatal)", exc_info=True)
    try:
        barrier.wait(timeout=180)
    except threading.BrokenBarrierError:
        pass


async def warm_up_engines():
    log.info("Warming up %d OCR worker(s) x %d ONNX thread(s)...", OCR_WORKERS, OCR_THREADS)
    t0 = time.perf_counter()
    loop = asyncio.get_running_loop()
    barrier = threading.Barrier(OCR_WORKERS)
    await asyncio.gather(*[loop.run_in_executor(OCR_POOL, _warmup_task, barrier) for _ in range(OCR_WORKERS)])
    log.info("OCR engines ready in %.1fs", time.perf_counter() - t0)


def now_local() -> datetime:
    return datetime.now(TZ)


# ----------------------------------------------------------------- Data Models
@dataclass
class Batch:
    chat_id: int
    started: float
    total: int = 0
    done: int = 0
    sent: int = 0
    new: int = 0
    dup: int = 0
    no_email: int = 0
    failed: int = 0
    lines: list = field(default_factory=list)
    failed_jobs: list = field(default_factory=list)
    running: dict = field(default_factory=dict)
    progress_msg: object = None
    last_added: float = 0.0
    finished: bool = False
    pending_buffer: list = field(default_factory=list)
    active_dispatched: int = 0


@dataclass
class Job:
    batch: Batch
    member: dict
    message: object
    file_id: str
    seq: int
    queued_at: float
    status: str = "failed"
    err: str = ""
    email: str | None = None
    extracted: dict = field(default_factory=dict)
    count: object = None
    t: dict = field(default_factory=lambda: {"dl": 0.0, "ocr": 0.0, "db": 0.0, "wait": 0.0, "total": 0.0, "pass": None})


BATCHES: dict[int, Batch] = {}


async def process_job(bot, job: Job) -> None:
    member, msg = job.member, job.message
    loop = asyncio.get_running_loop()

    # STEP 1: Download
    log.info("[JOB #%d] [STEP 1/5] [DOWNLOAD] Downloading photo from Telegram CDN...", job.seq)
    t = time.perf_counter()
    tg_file = await tg_call(bot.get_file, job.file_id)
    raw_bytes = bytes(await tg_call(tg_file.download_as_bytearray))
    job.t["dl"] = time.perf_counter() - t
    log.info("[JOB #%d] [STEP 1/5] [DOWNLOAD] Complete in %.2fs (%d KB)", job.seq, job.t["dl"], len(raw_bytes) // 1024)

    # STEP 2 & 3: 20x RapidOCR Multi-Pass
    t = time.perf_counter()
    extracted, used_pass = await loop.run_in_executor(OCR_POOL, ocr_task, raw_bytes, job.seq)
    job.t["ocr"] = time.perf_counter() - t
    job.t["pass"] = used_pass
    job.extracted = extracted
    email = extracted.get("email")
    job.email = email

    # STEP 4: Entity Logging
    log.info(
        "[JOB #%d] [STEP 4/5] [ENTITIES] Email: '%s' | Handle: @%s | Name: '%s' | Location: %s | Niche: %s",
        job.seq, email or "NOT_DETECTED", extracted.get("instagram_username") or "none",
        extracted.get("full_name"), extracted.get("location") or "none", extracted.get("niche") or "none"
    )

    # STEP 5: Supabase Persistence
    t = time.perf_counter()
    log.info("[JOB #%d] [STEP 5/5] [SUPABASE] Committing record to database...", job.seq)
    if not email:
        await run_db(lambda: db.table("creator_submissions").insert({
            "team_member_id": member["id"],
            "telegram_message_id": msg.message_id,
            "status": "email_not_found",
            "extracted_username": extracted.get("instagram_username"),
            "extracted_data": {k: v for k, v in extracted.items() if k != "email"},
        }).execute())
        job.status = "email_not_found"
        job.t["db"] = time.perf_counter() - t
        return

    rpc = await run_db(lambda: db.rpc("register_creator_lead", {
        "p_email": email,
        "p_username": extracted.get("instagram_username"),
        "p_full_name": extracted.get("full_name") or "UNKNOWN",
        "p_followers": extracted.get("followers"),
        "p_following": extracted.get("following"),
        "p_post_count": extracted.get("post_count"),
        "p_location": extracted.get("location"),
        "p_niche": extracted.get("niche"),
        "p_bio": extracted.get("bio"),
        "p_member_id": member["id"],
    }).execute())

    result = rpc.data[0] if isinstance(rpc.data, list) else rpc.data
    if not result or not result.get("creator_id"):
        raise RuntimeError("Database registration returned an empty payload.")

    creator_id = result["creator_id"]
    is_new = bool(result.get("is_new"))

    await run_db(lambda: db.table("creator_submissions").insert({
        "team_member_id": member["id"],
        "creator_id": creator_id,
        "telegram_message_id": msg.message_id,
        "status": "new" if is_new else "duplicate",
        "extracted_username": extracted.get("instagram_username"),
        "extracted_email": email,
    }).execute())

    try:
        job.count = await get_daily_count(str(member["id"]))
    except Exception:
        job.count = "?"

    job.status = "new" if is_new else "duplicate"
    job.t["db"] = time.perf_counter() - t
    log.info("[JOB #%d] [COMPLETED] Status: %s in %.2fs (OCR: %.2fs)", job.seq, job.status, time.perf_counter() - job.queued_at, job.t["ocr"])


def build_caption(job: Job) -> str:
    b, ex, t = job.batch, job.extracted, job.t
    status_header = {
        "new": "✅ [STATUS: NEW UNIQUE LEAD]",
        "duplicate": "⚠️ [STATUS: DUPLICATE LEAD]",
        "email_not_found": "❌ [STATUS: NO BUSINESS EMAIL DETECTED]",
        "failed": "🛑 [STATUS: FAILED TO PROCESS]",
    }[job.status]

    lines = [
        f"{status_header}  (#{job.seq})",
        f"Batch: {b.done}/{b.total} processed | Time: {t['total']:.1f}s",
        "----------------------------------------",
    ]
    if job.status == "failed":
        lines.append(f"Error: {job.err}")
    else:
        if job.email:
            lines.append(f"Email: {job.email}")
        lines += [
            f"Instagram: @{ex.get('instagram_username') or 'not detected'}",
            f"Name: {ex.get('full_name') or 'UNKNOWN'}",
            f"Posts: {_fmt(ex.get('post_count'))}",
            f"Followers: {_fmt(ex.get('followers'))}",
            f"Following: {_fmt(ex.get('following'))}",
            f"Location: {ex.get('location') or '—'}",
            f"Niche: {ex.get('niche') or '—'}",
        ]
        if job.status in ("new", "duplicate"):
            lines += ["", f"Daily Score: {job.count}/{DAILY_TARGET} unique leads"]

    pass_txt = f" (pass {t['pass']}/3)" if t.get("pass") else ""
    lines += [
        "----------------------------------------",
        f"Diagnostics: Wait {t['wait']:.1f}s | DL {t['dl']:.1f}s | OCR {t['ocr']:.1f}s{pass_txt} | DB {t['db']:.1f}s",
    ]
    return "\n".join(lines)[:1020]


def summary_line(job: Job) -> str:
    ex, t = job.extracted, job.t
    uname = ex.get("instagram_username") or "none"
    if job.status == "failed":
        return f"#{job.seq:02d} | 🛑 FAILED | Error: {job.err}"
    tag = {"new": "✅ NEW", "duplicate": "⚠️ DUP", "email_not_found": "❌ NO_EMAIL"}[job.status]
    return f"#{job.seq:02d} | {tag:<9} | {job.email or '—':<28} | @{uname:<18} | {_fmt(ex.get('followers'))} followers | {t['total']:.1f}s"


async def send_result(bot, job: Job, caption: str):
    try:
        await tg_call(job.message.reply_photo, photo=job.file_id, caption=caption)
    except Exception:
        await tg_call(bot.send_photo, chat_id=job.batch.chat_id, photo=job.file_id, caption=caption)


async def queue_worker(app: Application, wid: int):
    q: asyncio.Queue = app.bot_data["queue"]
    bot = app.bot
    while True:
        job: Job = await q.get()
        b = job.batch
        started = time.perf_counter()
        job.t["wait"] = time.time() - job.queued_at
        b.running[job.seq] = time.time()

        # Capture actual exception text instead of swallowing it
        success = False
        last_exc: Exception | None = None
        for attempt in range(2):
            try:
                await process_job(bot, job)
                success = True
                break
            except Exception as exc:
                last_exc = exc
                log.warning("[JOB #%d] Attempt %d failed: %s", job.seq, attempt + 1, exc, exc_info=True)
                await asyncio.sleep(1.0)

        if not success:
            job.status = "failed"
            job.err = short_err(last_exc) if last_exc else "Unknown failure"
            b.failed_jobs.append(job)

        job.t["total"] = time.perf_counter() - started
        b.running.pop(job.seq, None)
        b.done += 1
        if job.status == "new":
            b.new += 1
        elif job.status == "duplicate":
            b.dup += 1
        elif job.status == "email_not_found":
            b.no_email += 1
        else:
            b.failed += 1

        try:
            await send_result(bot, job, build_caption(job))
        except Exception:
            log.exception("Could not dispatch result message for #%d", job.seq)

        b.lines.append((job.seq, summary_line(job)))
        b.sent += 1
        q.task_done()

        # Refill queue: Keep active queue filled up to BATCH_CHUNK_SIZE
        b.active_dispatched = max(0, b.active_dispatched - 1)
        if b.pending_buffer and b.active_dispatched < BATCH_CHUNK_SIZE:
            next_job = b.pending_buffer.pop(0)
            b.active_dispatched += 1
            await q.put(next_job)


def progress_text(b: Batch, final: bool = False) -> str:
    now = time.time()
    elapsed = now - b.started
    total = max(b.total, 1)
    filled = int(10 * b.done / total)
    bar = "=" * filled + "-" * (10 - filled)
    running = sorted(b.running.items())
    running_txt = ", ".join(f"#{s} ({now - t0:.0f}s)" for s, t0 in running[:6]) or "None"
    waiting = max(0, b.total - b.done - len(b.running))

    timing = f"Elapsed: {fmt_secs(elapsed)}"
    if b.done:
        avg = elapsed / b.done
        timing += f" | Avg: {avg:.1f}s/img"
        if not final and b.done < b.total:
            timing += f" | ETA: ~{fmt_secs(avg * (b.total - b.done))}"

    title = "BATCH COMPLETED" if final else "PROCESSING BATCH"
    chunk_info = f" (Chunk window: {BATCH_CHUNK_SIZE})" if b.total > BATCH_CHUNK_SIZE else ""

    text = (
        f"[{title}]{chunk_info}\n"
        f"[{bar}] {b.done}/{b.total}\n\n"
        f"Verified Leads: {b.new} | Duplicate: {b.dup} | No Email: {b.no_email} | Failed: {b.failed}\n"
    )
    if not final:
        text += f"Active Slots: {running_txt}\nPending in Queue: {waiting}\n"
    text += f"{timing}\nWorkers Active: {OCR_WORKERS} Parallel slots"
    return text


async def batch_watcher(bot, member: dict, b: Batch):
    try:
        b.progress_msg = await tg_call(bot.send_message, b.chat_id, progress_text(b))
    except Exception:
        log.exception("Could not initiate progress notification")

    last_text = ""
    while True:
        await asyncio.sleep(PROGRESS_EVERY)
        if b.sent >= b.total and len(b.pending_buffer) == 0 and time.time() - b.last_added >= BATCH_IDLE_SECS:
            b.finished = True
            break
        text = progress_text(b)
        if b.progress_msg and text != last_text:
            last_text = text
            await safe_edit(b.progress_msg, text)

    if b.progress_msg:
        await safe_edit(b.progress_msg, progress_text(b, final=True))

    try:
        count = await get_daily_count(str(member["id"]))
    except Exception:
        count = "?"

    header = (
        f"FINAL BATCH AUDIT\n"
        f"Processed {b.total} screenshots in {fmt_secs(time.time() - b.started)}\n"
        f"New Unique: {b.new} | Duplicate: {b.dup} | No Email: {b.no_email} | Failed: {b.failed}\n"
        f"Your Total Unique Leads Today: {count}/{DAILY_TARGET}\n"
        f"{'=' * 40}\n"
    )
    body = "\n".join(line for _, line in sorted(b.lines))
    full_report = header + body

    for i in range(0, len(full_report), 3800):
        await tg_call(bot.send_message, b.chat_id, full_report[i:i + 3800])

    if b.failed_jobs:
        await tg_call(
            bot.send_message,
            b.chat_id,
            f"ATTENTION: {len(b.failed_jobs)} screenshot(s) could not be processed. Dispatched below for review:"
        )
        for failed_job in b.failed_jobs:
            caption = f"FAILED SCREENSHOT #{failed_job.seq}\nReason: {failed_job.err}\nPlease re-send this screenshot."
            try:
                await tg_call(bot.send_photo, chat_id=b.chat_id, photo=failed_job.file_id, caption=caption)
            except Exception:
                log.exception("Could not dispatch failed photo notification for #%d", failed_job.seq)


# ----------------------------------------------------------------- Telegram Handlers
def is_admin(uid: int) -> bool:
    return uid == ADMIN_ID


_MEMBER_CACHE: dict[int, tuple[float, dict]] = {}
_MEMBER_TTL = 60.0


async def get_member(uid: int):
    cached = _MEMBER_CACHE.get(uid)
    if cached and time.time() - cached[0] < _MEMBER_TTL:
        return cached[1]
    res = await run_db(lambda: db.table("team_members").select("*").eq("telegram_user_id", uid).eq("active", True).limit(1).execute())
    member = res.data[0] if res.data else None
    if member:
        _MEMBER_CACHE[uid] = (time.time(), member)
    else:
        _MEMBER_CACHE.pop(uid, None)
    return member


async def get_daily_count(member_id: str) -> int:
    today_iso = now_local().date().isoformat()
    res = await run_db(lambda: db.rpc("get_member_daily_progress", {"p_member_id": member_id, "p_day": today_iso}).execute())
    data = res.data[0] if isinstance(res.data, list) else res.data
    return int(data.get("email_count", 0)) if data else 0


def _fmt(val):
    return val if val is not None else "—"


def short_err(exc: Exception) -> str:
    text = re.sub(r"<[^>]+>", " ", str(exc))
    text = re.sub(r"\\\\r\\\\n|\\r\\n|\s+", " ", text).strip()
    return text[:160]


async def reply(update: Update, text: str):
    if update.effective_message:
        await update.effective_message.reply_text(text)


async def tg_call(fn, *args, retries: int = 5, **kwargs):
    for attempt in range(retries):
        try:
            return await fn(*args, **kwargs)
        except RetryAfter as exc:
            wait = exc.retry_after
            wait = wait.total_seconds() if hasattr(wait, "total_seconds") else float(wait)
            log.warning("Telegram flood limit reached, sleeping %.1fs", wait)
            await asyncio.sleep(wait + 0.5)
        except (TimedOut, NetworkError) as exc:
            log.warning("Telegram network issue (%s), retry %d/%d", exc, attempt + 1, retries)
            await asyncio.sleep(1 + attempt)
    return await fn(*args, **kwargs)


async def safe_edit(msg, text: str):
    try:
        await tg_call(msg.edit_text, text)
    except BadRequest as exc:
        if "not modified" not in str(exc).lower():
            log.debug("Message edit omitted: %s", exc)
    except Exception:
        pass


def fmt_secs(s: float) -> str:
    s = int(max(0, s))
    return f"{s // 60:02d}:{s % 60:02d}"


async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    user = update.effective_user
    if not user:
        return
    log.info("Received /start from @%s (ID: %d)", user.username, user.id)
    if is_admin(user.id):
        await run_db(lambda: db.table("team_members").upsert({
            "telegram_user_id": user.id, "telegram_username": user.username,
            "display_name": user.full_name or "Admin", "role": "admin", "active": True,
        }, on_conflict="telegram_user_id").execute())
        await reply(update, "Registered as admin.\nSend Instagram profile screenshots (one or many) to extract leads.")
    elif await get_member(user.id):
        await reply(update, "Welcome back. Send your creator screenshots to begin extraction.")
    else:
        await reply(update, "Access restricted. Please contact the administrator to be allowlisted.")


async def status_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE):
    user = update.effective_user
    if not user or not await get_member(user.id):
        return
    q: asyncio.Queue = context.application.bot_data["queue"]
    status_text = (
        "SYSTEM HEALTH MONITOR\n"
        f"Engine: Online\n"
        f"Parallel OCR Slots: {OCR_WORKERS} (x{OCR_THREADS} ONNX threads)\n"
        f"Throttled Chunk Window: {BATCH_CHUNK_SIZE} images\n"
        f"Database Concurrency: {DB_MAX_CONCURRENCY}\n"
        f"Active Processing Queue: {q.qsize()}"
    )
    await reply(update, status_text)


async def process_photo(update: Update, context: ContextTypes.DEFAULT_TYPE):
    user, msg = update.effective_user, update.effective_message
    if not user or not msg or (update.effective_chat and update.effective_chat.type != ChatType.PRIVATE):
        return

    log.info("--- [NEW SCREENSHOT ENQUEUED] from @%s (ID: %d) ---", user.username, user.id)
    try:
        member = await get_member(user.id)
    except Exception:
        log.exception("Member lookup failed")
        await msg.reply_text("Temporary database error, please resend this screenshot.")
        return
    if not member:
        log.warning("User %d is unauthorized.", user.id)
        await msg.reply_text("You are not registered. Ask the admin to add you.")
        return

    now = time.time()
    batch = BATCHES.get(user.id)
    if batch is None or batch.finished:
        batch = Batch(chat_id=msg.chat_id, started=now)
        BATCHES[user.id] = batch
        batch.watcher = asyncio.create_task(batch_watcher(context.bot, member, batch))

    batch.total += 1
    batch.last_added = now
    job = Job(batch=batch, member=member, message=msg, file_id=msg.photo[-1].file_id,
              seq=batch.total, queued_at=now)

    q: asyncio.Queue = context.application.bot_data["queue"]

    if batch.active_dispatched < BATCH_CHUNK_SIZE and q.qsize() < BATCH_CHUNK_SIZE:
        batch.active_dispatched += 1
        await q.put(job)
    else:
        batch.pending_buffer.append(job)


# ----------------------------------------------------------------- Health Server & Runner
class HealthCheckHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b"Bot service healthy")

    def log_message(self, format, *args):
        pass


def run_web_server():
    port = int(os.getenv("PORT", 8080))
    server = HTTPServer(("0.0.0.0", port), HealthCheckHandler)
    server.serve_forever()


async def post_init(app: Application):
    app.bot_data["queue"] = asyncio.Queue()
    _get_db_sem()
    await warm_up_engines()
    app.bot_data["workers"] = [
        asyncio.create_task(queue_worker(app, i)) for i in range(OCR_WORKERS + IO_EXTRA_WORKERS)
    ]
    log.info("System ready. Initialized %d worker threads (Chunk limit: %d)",
             OCR_WORKERS + IO_EXTRA_WORKERS, BATCH_CHUNK_SIZE)


async def post_shutdown(app: Application):
    for w in app.bot_data.get("workers", []):
        w.cancel()
    OCR_POOL.shutdown(wait=False, cancel_futures=True)


def main():
    if os.getenv("RUN_HEALTH_SERVER", "0") == "1":
        threading.Thread(target=run_web_server, daemon=True).start()
        log.info("Health check server running on port %s", os.getenv("PORT", 8080))

    req = HTTPXRequest(connection_pool_size=32, connect_timeout=30.0, read_timeout=60.0,
                       write_timeout=60.0, pool_timeout=30.0)
    app = (
        Application.builder()
        .token(BOT_TOKEN)
        .request(req)
        .concurrent_updates(True)
        .post_init(post_init)
        .post_shutdown(post_shutdown)
        .build()
    )
    app.add_handler(CommandHandler("start", start))
    app.add_handler(CommandHandler("status", status_cmd))
    app.add_handler(MessageHandler(filters.PHOTO, process_photo))

    log.info("Starting production scraper engine with throttled chunk queue (Size: %d)", BATCH_CHUNK_SIZE)
    app.run_polling(allowed_updates=Update.ALL_TYPES)


if __name__ == "__main__":
    main()