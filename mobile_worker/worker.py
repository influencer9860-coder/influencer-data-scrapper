"""Claim screenshots from BrandCollabz and run the shared OCR pipeline."""

import argparse
import json
import logging
import os
from pathlib import Path
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

LOG = logging.getLogger("brandcollabz.worker")
MAX_IMAGE = 10 * 1024 * 1024
CLAIM_PATH = "/api/extraction/jobs"


class NoRedirects(HTTPRedirectHandler):
    def redirect_request(self, *_args, **_kwargs):
        return None


class Backend:
    def __init__(self, origin, token):
        parsed = urlsplit(origin)
        if (parsed.scheme != "https" or not parsed.hostname or parsed.username or parsed.password
                or parsed.path not in ("", "/") or parsed.query or parsed.fragment):
            raise ValueError("BACKEND_URL must be an HTTPS origin")
        self.origin = origin.rstrip("/")
        self.headers = {"X-Worker-Token": token} if token else {}
        self.opener = build_opener(NoRedirects())

    def request(self, path, *, data=None, lease=None, image=False):
        if not path.startswith(CLAIM_PATH + "/") or path.startswith("//"):
            raise ValueError("Unexpected job URL")
        headers = dict(self.headers)
        if lease:
            headers["X-Lease-Token"] = lease
        if data is not None:
            headers["Content-Type"] = "application/json"
        encoded = json.dumps(data).encode() if data is not None else None
        with self.opener.open(Request(self.origin + path, data=encoded, headers=headers), timeout=90) as response:
            if response.status == 204:
                return None
            limit = MAX_IMAGE if image else 256 * 1024
            result = response.read(limit + 1)
            if not result or len(result) > limit:
                raise ValueError("Invalid response size")
            return result if image else json.loads(result)


def extract_pair(profile, contact, sequence, read_image):
    result, _ = read_image(profile, sequence)
    if contact is None:
        return result
    settings = ("instagram_username", "full_name", "followers", "following", "post_count",
                "location", "niche", "bio")
    contact_result, _ = read_image(contact, sequence)
    for field in settings:
        if result.get(field) is None or result[field] in ("", "UNKNOWN"):
            result[field] = contact_result.get(field)
    profile_email, contact_email = result.get("email"), contact_result.get("email")
    result["email"] = (contact_email or profile_email
                       if not profile_email or not contact_email or profile_email == contact_email
                       else None)
    return result


def report_with_retry(backend, path, payload):
    for delay in (2, 5, None):
        try:
            return backend.request(path, data=payload)
        except HTTPError as error:
            if error.code not in (408, 429, 500, 502, 503, 504) or delay is None:
                raise
        except (URLError, TimeoutError):
            if delay is None:
                raise
        time.sleep(delay)


def download_capture(backend, path, lease, has_contact):
    images = {}
    for role in ("profile", "contact") if has_contact else ("profile",):
        try:
            images[role] = backend.request(path + "/images/" + role, lease=lease, image=True)
        except HTTPError as error:
            if not has_contact or error.code not in (404, 410, 502):
                raise
            LOG.warning("%s image unavailable (HTTP %s); checking the other image", role, error.code)
    if not images:
        raise ValueError("No capture images were available")
    if "profile" not in images:
        return images["contact"], None
    return images["profile"], images.get("contact")


def process_job(backend, job, read_image):
    from uuid import UUID

    capture = str(UUID(job["captureId"]))
    lease = str(UUID(job["leaseToken"]))
    path = f"{CLAIM_PATH}/{capture}"
    try:
        profile, contact = download_capture(backend, path, lease, bool(job["contactUrl"]))
        result = extract_pair(profile, contact, job["attempt"], read_image)
    except Exception as error:
        LOG.warning("Capture %s could not be processed (%s)", capture, type(error).__name__)
        report_with_retry(backend, path + "/fail", {
            "leaseToken": lease, "retryable": True, "reason": "Image download or OCR failed",
        })
        return
    handle = result.get("instagram_username")
    if not handle:
        LOG.warning("Capture %s did not contain a readable Instagram username", capture)
        report_with_retry(backend, path + "/fail", {
            "leaseToken": lease, "retryable": False, "reason": "Instagram username not readable",
        })
        return
    report_with_retry(backend, path + "/complete", {
        "leaseToken": lease, "handle": handle, "followers": result.get("followers"),
        "email": result.get("email"),
        "fullName": result.get("full_name") if result.get("full_name") != "UNKNOWN" else None,
        "location": result.get("location"),
    })
    LOG.info("Capture %s is ready for admin review", capture)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--smoke", action="store_true", help="Run local OCR without claiming any capture")
    mode.add_argument("--once", action="store_true", help="Claim at most one capture")
    parser.add_argument("--profile", type=Path, help="Profile image for the local smoke test")
    parser.add_argument("--contact", type=Path, help="Optional Contact image for the local smoke test")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if (args.profile or args.contact) and not args.smoke:
        parser.error("--profile and --contact are only for --smoke")
    if args.contact and not args.profile:
        parser.error("--contact requires --profile")

    os.environ.setdefault("OCR_WORKERS", "1")
    os.environ.setdefault("OCR_THREADS", "2")
    from functools import partial
    from bot.ocr import ocr_task as extract_ocr
    ocr_task = partial(extract_ocr, strict_email=True)

    if args.smoke:
        if args.profile:
            result = extract_pair(args.profile.read_bytes(),
                                  args.contact.read_bytes() if args.contact else None, 1, ocr_task)
            print(json.dumps(result, ensure_ascii=False))
        else:
            from io import BytesIO
            from PIL import Image, ImageDraw

            image = Image.new("RGB", (720, 280), "white")
            draw = ImageDraw.Draw(image)
            draw.text((30, 30), "test_creator\n1450 followers\nreview@gmail.com", fill="black")
            buffer = BytesIO()
            image.save(buffer, format="PNG")
            ocr_task(buffer.getvalue(), 1)
            LOG.info("RapidOCR loaded and processed a local test image")
        return
    backend = Backend(os.environ["BACKEND_URL"], os.environ.get("WORKER_TOKEN", ""))
    wait = 15
    while True:
        try:
            job = backend.request(CLAIM_PATH + "/claim", data={})
            if job:
                process_job(backend, job, ocr_task)
            if args.once:
                return
            wait = 15
            if not job:
                time.sleep(wait)
        except (OSError, ValueError, KeyError) as error:
            if isinstance(error, HTTPError) and error.code in (401, 403):
                raise SystemExit("Backend rejected WORKER_TOKEN") from None
            if args.once:
                raise
            LOG.warning("Worker will retry in %s seconds (%s)", wait, type(error).__name__)
            time.sleep(wait)
            wait = min(wait * 2, 120)


if __name__ == "__main__":
    main()
