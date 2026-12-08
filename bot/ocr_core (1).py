"""OCR core for the mobile staging worker.

Extraction logic (name / email / location / niche / stats) is IDENTICAL to the
PC bot (bot/main.py). On top of that this version adds:
  * extra retry passes (bio-crop 2x, hi-res, opposite polarity, bottom-crop for
    the Contact drawer) that keep running until the email is found,
  * a fallback email scanner for emails that OCR split across boxes,
  * engine auto-recovery if ONNX fails on the phone,
  * optional contact-screenshot email fallback inside ocr_task().

Env knobs (all optional):
  OCR_WIDTH=720          base working width (same default as PC)
  OCR_MAX_SECONDS=45     time budget per image for the extra passes
  OCR_EXTRA_PASSES=1     set 0 to behave exactly like the PC (3 passes only)
"""

from __future__ import annotations

import gc
import io
import logging
import os
import re
import threading
import time

import numpy as np
from email_validator import EmailNotValidError, validate_email
from PIL import Image, ImageEnhance, ImageFilter, ImageOps
from rapidocr_onnxruntime import RapidOCR

log = logging.getLogger("creator-bot.ocr")
CPU_COUNT = os.cpu_count() or 4
OCR_WORKERS = max(1, int(os.getenv("OCR_WORKERS", str(max(1, min(4, CPU_COUNT // 2))))))
OCR_THREADS = max(1, int(os.getenv("OCR_THREADS", str(max(1, CPU_COUNT // OCR_WORKERS)))))
TARGET_OCR_WIDTH = int(os.getenv("OCR_WIDTH", "720"))
MAX_OCR_SECONDS = float(os.getenv("OCR_MAX_SECONDS", "45"))
ENABLE_EXTRA_PASSES = os.getenv("OCR_EXTRA_PASSES", "1") != "0"

_tl = threading.local()


def _make_engine():
    try:
        return RapidOCR(intra_op_num_threads=OCR_THREADS)
    except Exception:
        return RapidOCR()


def get_engine():
    eng = getattr(_tl, "engine", None)
    if eng is None:
        log.info("Loading RapidOCR engine (ONNX Runtime) in thread %s...", threading.current_thread().name)
        eng = _make_engine()
        _tl.engine = eng
        log.info("RapidOCR initialized successfully in thread %s.", threading.current_thread().name)
    return eng


IATA_AIRPORT_CODES = {
    "DEL": "Delhi, India", "BOM": "Mumbai, India", "BLR": "Bengaluru, India",
    "HYD": "Hyderabad, India", "MAA": "Chennai, India", "CCU": "Kolkata, India",
    "PNQ": "Pune, India", "AMD": "Ahmedabad, India", "GOI": "Goa, India",
    "DXB": "Dubai, UAE", "LHR": "London, UK", "JFK": "New York, USA",
    "SFO": "San Francisco, USA", "SIN": "Singapore", "YYZ": "Toronto, Canada",
}

INDIAN_CITIES = {
    "mumbai": "Mumbai, India", "bombay": "Mumbai, India", "navi mumbai": "Navi Mumbai, India",
    "thane": "Thane, India", "pune": "Pune, India", "delhi": "Delhi, India",
    "new delhi": "New Delhi, India", "dilli": "Delhi, India", "noida": "Noida, India",
    "greater noida": "Greater Noida, India", "gurgaon": "Gurugram, India",
    "gurugram": "Gurugram, India", "faridabad": "Faridabad, India", "ghaziabad": "Ghaziabad, India",
    "bangalore": "Bengaluru, India", "bengaluru": "Bengaluru, India", "hyderabad": "Hyderabad, India",
    "secunderabad": "Hyderabad, India", "chennai": "Chennai, India", "madras": "Chennai, India",
    "kolkata": "Kolkata, India", "calcutta": "Kolkata, India", "ahmedabad": "Ahmedabad, India",
    "surat": "Surat, India", "vadodara": "Vadodara, India", "baroda": "Vadodara, India",
    "rajkot": "Rajkot, India", "jaipur": "Jaipur, India", "jodhpur": "Jodhpur, India",
    "udaipur": "Udaipur, India", "kota": "Kota, India", "lucknow": "Lucknow, India",
    "kanpur": "Kanpur, India", "varanasi": "Varanasi, India", "banaras": "Varanasi, India",
    "prayagraj": "Prayagraj, India", "allahabad": "Prayagraj, India", "agra": "Agra, India",
    "indore": "Indore, India", "bhopal": "Bhopal, India", "gwalior": "Gwalior, India",
    "jabalpur": "Jabalpur, India", "chandigarh": "Chandigarh, India", "mohali": "Mohali, India",
    "panchkula": "Panchkula, India", "ludhiana": "Ludhiana, India", "amritsar": "Amritsar, India",
    "jalandhar": "Jalandhar, India", "patna": "Patna, India", "ranchi": "Ranchi, India",
    "jamshedpur": "Jamshedpur, India", "bhubaneswar": "Bhubaneswar, India", "cuttack": "Cuttack, India",
    "guwahati": "Guwahati, India", "shillong": "Shillong, India", "nagpur": "Nagpur, India",
    "nashik": "Nashik, India", "aurangabad": "Chhatrapati Sambhajinagar, India",
    "kolhapur": "Kolhapur, India", "goa": "Goa, India", "panaji": "Goa, India",
    "kochi": "Kochi, India", "cochin": "Kochi, India", "trivandrum": "Thiruvananthapuram, India",
    "thiruvananthapuram": "Thiruvananthapuram, India", "calicut": "Kozhikode, India",
    "kozhikode": "Kozhikode, India", "coimbatore": "Coimbatore, India", "madurai": "Madurai, India",
    "mysore": "Mysuru, India", "mysuru": "Mysuru, India", "mangalore": "Mangaluru, India",
    "mangaluru": "Mangaluru, India", "visakhapatnam": "Visakhapatnam, India", "vizag": "Visakhapatnam, India",
    "vijayawada": "Vijayawada, India", "dehradun": "Dehradun, India", "rishikesh": "Rishikesh, India",
    "shimla": "Shimla, India", "manali": "Manali, India", "srinagar": "Srinagar, India",
    "jammu": "Jammu, India", "raipur": "Raipur, India", "dhanbad": "Dhanbad, India",
}

INDIAN_STATES = {
    "odisha": "Odisha, India", "orissa": "Odisha, India", "maharashtra": "Maharashtra, India",
    "karnataka": "Karnataka, India", "tamil nadu": "Tamil Nadu, India", "kerala": "Kerala, India",
    "gujarat": "Gujarat, India", "rajasthan": "Rajasthan, India", "punjab": "Punjab, India",
    "haryana": "Haryana, India", "uttar pradesh": "Uttar Pradesh, India", "madhya pradesh": "Madhya Pradesh, India",
    "bihar": "Bihar, India", "west bengal": "West Bengal, India", "assam": "Assam, India",
    "himachal pradesh": "Himachal Pradesh, India", "uttarakhand": "Uttarakhand, India",
    "telangana": "Telangana, India", "andhra pradesh": "Andhra Pradesh, India",
    "goa": "Goa, India", "kashmir": "Jammu & Kashmir, India",
}

GLOBAL_LOCATIONS = {
    "chicago": "Chicago, USA", "cambridge": "Cambridge, UK", "london": "London, UK",
    "manchester": "Manchester, UK", "dubai": "Dubai, UAE", "abu dhabi": "Abu Dhabi, UAE",
    "sharjah": "Sharjah, UAE", "new york": "New York, USA", "nyc": "New York, USA",
    "los angeles": "Los Angeles, USA", "la": "Los Angeles, USA", "san francisco": "San Francisco, USA",
    "toronto": "Toronto, Canada", "vancouver": "Vancouver, Canada", "singapore": "Singapore",
    "bali": "Bali, Indonesia", "sydney": "Sydney, Australia", "melbourne": "Melbourne, Australia",
}

NICHE_RULES = {
    "Fashion & Style": (
        r"\b(fashion|style|stylist|ootd|wardrobe|clothing|outfits?|couture|ethnic|"
        r"hauls?|saree|dresses|zara|h&m|lookbook|streetwear|menswear|womenswear)\b"
    ),
    "Beauty & Skincare": (
        r"\b(beauty|skincare|skin\s*care|makeup|mua|cosmetics|haircare|hair\s*care|"
        r"dermat|glow|aesthetics|lipstick|fragrance|perfume)\b"
    ),
    "Lifestyle": (
        r"\b(lifestyle|daily\s*vlogs?|vlogger|vlogs?|day\s*in\s*my\s*life|living|"
        r"aesthetic|lifestyleblogger|routine|life\s*updates?)\b"
    ),
    "UGC & Creator Economy": (
        r"\b(ugc|ugc\s*creator|content\s*creator|digital\s*creator|video\s*creator|"
        r"reel\s*creator|influencer|pr\s*friendly|brand\s*collabs?|spill\s*drish)\b"
    ),
    "Fitness & Nutrition": (
        r"\b(fitness|gym|workout|health|wellness|nutrition|trainer|yoga|bodybuilding|"
        r"calisthenics|crossfit|running|athlete|physique|fitfam|weightloss)\b"
    ),
    "Food & Culinary": (
        r"\b(food|foodie|recipes?|cooking|cook|chef|baker|baking|cafe|street\s*food|"
        r"restaurants?|gourmet|vegetarian|vegan|kitchen|dining|delish)\b"
    ),
    "Travel & Hospitality": (
        r"\b(travel|traveler|traveller|wanderlust|explorer|backpacking|hotels?|resorts?|"
        r"mountains|beaches|itinerary|nomad|vacation|trips?)\b"
    ),
    "Tech & Gadgets": (
        r"\b(tech|technology|coding|developer|software|gadgets?|ai|artificial\s*intelligence|"
        r"machine\s*learning|unboxing|tech\s*reviews?|cyber|web3|crypto)\b"
    ),
    "Business & Finance": (
        r"\b(business|finance|entrepreneur|founder|ceo|startup|investing|investor|"
        r"stocks?|trading|money|real\s*estate|marketing|consultant)\b"
    ),
    "Parenting & Family": (
        r"\b(mom|motherhood|parenting|dad|family|baby|toddler|kids|pregnancy|momblogger)\b"
    ),
    "Entertainment & Comedy": (
        r"\b(comedy|comedian|standup|humor|actor|acting|theatre|cinema|memes?|entertainment)\b"
    ),
    "Dance & Performance": (
        r"\b(dance|dancer|choreographer|choreography|zumba|classical\s*dance|hiphop)\b"
    ),
    "Art & Photography": (
        r"\b(artist|art|painting|sketching|photographer|photography|filmmaker|cinematography|designer|design|architect)\b"
    ),
    "Modeling & Editorial": (
        r"\b(model|modeling|editorial|runway|pageant|commercial\s*model|photoshoots?)\b"
    ),
    "Education & Books": (
        r"\b(educator|teacher|study|books?|bookstagram|reader|literature|coaching|motivation|mentor)\b"
    ),
}

# Complete Unicode Emoji and Dingbat Filter
EMOJI_PATTERN = re.compile(
    "["
    "\U0001F1E0-\U0001F1FF"
    "\U0001F300-\U0001F5FF"
    "\U0001F600-\U0001F64F"
    "\U0001F680-\U0001F6FF"
    "\U0001F700-\U0001F77F"
    "\U0001F780-\U0001F7FF"
    "\U0001F800-\U0001F8FF"
    "\U0001F900-\U0001F9FF"
    "\U0001FA00-\U0001FA6F"
    "\U0001FA70-\U0001FAFF"
    "\U00002702-\U000027B0"
    "\U000024C2-\U0001F251"
    "\u2600-\u27BF"
    "\uFE0E-\uFE0F"
    "\u200D"
    "]+",
    flags=re.UNICODE,
)

PRONOUN_RE = re.compile(
    r"(?i)\b(?:she|he|they|her|him|them|his|hers|its|xe|ze)\s*/\s*(?:she|he|they|her|him|them|his|hers|its|xe|ze)(?:\s*/\s*\w+)?\b"
)

VALID_TLD_RE = re.compile(
    r"\.(com|in|co\.in|org|net|io|ai|me|co|app|agency|media|info|biz|tech|store|xyz|live|tv|uk|us|ca|ae|de|fr|global)$",
    re.I,
)

EMAIL_RE = re.compile(r"(?i)(?<![A-Z0-9._%+-])[A-Z0-9][A-Z0-9._%+-]*@[A-Z0-9.-]+\.[A-Z]{2,}(?![A-Z0-9.-])")
HANDLE_RE = re.compile(r"^[A-Za-z0-9._]{2,30}$")
COUNT_TOKEN_RE = re.compile(r"(?i)(?<![A-Za-z0-9])([0-9][0-9,.]*\s*[KMB]?)(?![A-Za-z])")
NUM_ONLY_RE = re.compile(r"^[0-9][0-9,.\s]*[KMBkmb]?$")

DOMAIN_TYPOS = {
    "gmai.com": "gmail.com", "gmial.com": "gmail.com", "gamil.com": "gmail.com",
    "gmaill.com": "gmail.com", "gmai1.com": "gmail.com", "yaho.com": "yahoo.com",
    "yahou.com": "yahoo.com", "outlok.com": "outlook.com", "hotmial.com": "hotmail.com", "icld.com": "icloud.com",
}

PROVIDER_DOMAINS = sorted(
    [
        "gmail.com", "googlemail.com", "yahoo.com", "yahoo.in", "yahoo.co.in", "outlook.com",
        "hotmail.com", "icloud.com", "live.com", "rediffmail.com", "proton.me", "protonmail.com", "me.com",
    ],
    key=len,
    reverse=True,
)
_TRIM_CHARS = "<>()[]{}.,;:!?'\"-–—|•·¦/\u2502\u2503 "


def repair_missing_at(token: str) -> str | None:
    if not token or "@" in token:
        return None
    t = token.strip(_TRIM_CHARS)
    low = t.lower()
    for dom in PROVIDER_DOMAINS:
        if not low.endswith(dom):
            continue
        local = t[: -len(dom)]
        if len(local) < 3:
            continue
        last, prev = local[-1], local[-2]
        junk_symbol = (not last.isalnum()) and last not in "._-"
        junk_capital = last.isupper() and (prev.islower() or prev.isdigit())
        junk_six = last == "6" and (prev.isalnum() or prev in "._")
        if (junk_symbol or junk_capital or junk_six) and len(local) - 1 >= 3:
            local = local[:-1]
        local = local.rstrip("._-")
        if len(local) < 2:
            continue
        return f"{local}@{dom}"
    return None


def parse_count(value: str | None) -> int | None:
    if not value:
        return None
    match = COUNT_TOKEN_RE.search(str(value).replace("\u00a0", " "))
    if not match:
        return None
    token = re.sub(r"\s+", "", match.group(1)).upper()
    suffix = token[-1] if token[-1:] in {"K", "M", "B"} else ""
    number = token[:-1] if suffix else token
    if not suffix and re.fullmatch(r"\d{1,3}([.,]\d{3})+", number):
        number = re.sub(r"[.,]", "", number)
    else:
        number = number.replace(",", "")
    try:
        multiplier = {"": 1, "K": 1_000, "M": 1_000_000, "B": 1_000_000_000}[suffix]
        result = int(float(number) * multiplier)
        return result if result >= 0 else None
    except (ValueError, OverflowError):
        return None


# ----------------------------------------------------------------- Entity Extraction
def clean_display_name(raw_name: str) -> tuple[str, str | None]:
    """Cleans emojis, bio subtitles, underscores, trailing quotes, and clamps to max 2 words."""
    clean = EMOJI_PATTERN.sub(" ", raw_name)
    clean = PRONOUN_RE.sub(" ", clean)
    clean = re.sub(r"('s)([A-Za-z])", r"\1 \2", clean)

    # Split on subtitle delimiters
    parts = re.split(r"\s*[|•·/–—\-~]\s*", clean.strip())
    name_candidate = parts[0].strip()
    tag = parts[1].strip() if len(parts) > 1 and len(parts[1].strip()) >= 3 else None

    # Replace glued underscores: Bhargavi_Vegiraju -> Bhargavi Vegiraju
    name_candidate = name_candidate.replace("_", " ")

    # Strip OCR punctuation/quotes (like the trailing apostrophe in Purvi Khirani')
    name_candidate = re.sub(r"[^A-Za-zÀ-ÿ\s'-]", " ", name_candidate)
    name_candidate = re.sub(r"\s+", " ", name_candidate).strip(" '\"-–—*.,;:!?`")

    # Split CamelCase if glued together by OCR
    if " " not in name_candidate and len(re.findall(r"(?<=[a-z])(?=[A-Z])", name_candidate)) == 1:
        name_candidate = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", name_candidate)

    # Strip trailing quotes from individual tokens
    raw_words = [w.strip(" '\"-–—*.,;:!?`") for w in name_candidate.split()]
    words = [w for w in raw_words if len(w) > 0]

    # Enforce strict 2-word maximum
    if len(words) > 2:
        final_name = f"{words[0]} {words[1]}"
    elif len(words) >= 1:
        final_name = " ".join(words)
    else:
        final_name = "UNKNOWN"

    return (final_name.title() if len(final_name) >= 2 else "UNKNOWN", tag)


class EmailEngine:
    @staticmethod
    def clean(raw_candidate: str, matched_username: str | None = None) -> str | None:
        if not raw_candidate or "@" not in raw_candidate:
            return None

        candidate = re.split(r"\.{2,}|…", raw_candidate)[0]
        candidate = re.sub(r"(?i)(\.(?:com|in|co\.in|org|net|io|ai|me|co|app|agency|media))(?:\s*(?:and\s*\d+\s*more|more).*)$", r"\1", candidate)
        candidate = candidate.replace("(at)", "@").replace("[at]", "@")
        candidate = candidate.strip(_TRIM_CHARS)

        match = EMAIL_RE.search(candidate)
        if not match:
            return None

        email = match.group(0).lower().rstrip(".,;:-–—|")
        if "@" not in email:
            return None

        local_part, domain = email.split("@", 1)

        # OCR can flatten a bio sentence into one token. Recover only when the
        # suffix exactly matches the creator handle with punctuation removed.
        glued_prefix = re.match(r"(?i)^(?:dmmeforcollabs?or|dmforcollabs?or)", local_part)
        if glued_prefix:
            handle = re.sub(r"[._]", "", (matched_username or "").lower())
            suffix = local_part[glued_prefix.end():]
            if len(handle) < 4 or suffix != handle:
                log.info("[EMAIL] Rejected ambiguous bio prefix")
                return None
            local_part = suffix
            log.info("[EMAIL] Recovered handle-matching address from a joined bio phrase")

        # 1. Strip common prefix words
        local_part = re.sub(
            r"(?i)^.*?(?:collabs?|collaborat(?:e|ions?)|paid|pr|work|business|biz|enquir(?:y|ies)|queries|query|bookings?|email|mail|dm|contact|reach|connect|for)[-_:/|~]+\s*",
            "", local_part
        )
        # 2. Strip leading punctuation / symbols / envelope glyph remnants
        local_part = re.sub(r"^[|¦!\\/:\-~._•·]+", "", local_part)

        # 3. Strip OCR ghost prefix matching username (e.g. lyourbeautsquad -> yourbeautsquad)
        if matched_username:
            u_clean = re.sub(r"[._]", "", matched_username.lower())
            if u_clean and len(u_clean) >= 4:
                for prefix in ("l", "i", "1", "|", "¦", "•"):
                    if local_part.startswith(prefix) and (
                        local_part[len(prefix):].startswith(u_clean) or local_part[len(prefix):] == u_clean
                    ):
                        log.info("  [EMAIL SCRUB] Stripped ghost prefix '%s' matching @%s", prefix, matched_username)
                        local_part = local_part[len(prefix):]
                        break

        local_part = re.sub(r"^[^a-z0-9]+", "", local_part)

        if domain in DOMAIN_TYPOS:
            domain = DOMAIN_TYPOS[domain]

        if not VALID_TLD_RE.search(domain):
            return None

        if domain in {"gmail.com", "googlemail.com"} and len(local_part) < 6:
            return None
        if len(local_part) < 2:
            return None

        repaired_email = f"{local_part}@{domain}"
        try:
            return validate_email(repaired_email, check_deliverability=False).normalized.lower()
        except EmailNotValidError:
            return None
        except Exception:
            return repaired_email if "@" in repaired_email and "." in domain else None


class GeoLocator:
    @staticmethod
    def _clean_token(t: str) -> str:
        t = re.sub(r"^[^a-zA-Z0-9]+", "", t)
        t = re.sub(r"[^a-zA-Z0-9]+$", "", t)
        if len(t) > 4 and t[0] in "PpQq09" and t[1].isupper():
            t = t[1:]
        return t

    @classmethod
    def detect(cls, bio_text: str) -> str | None:
        """Strictly detects location from the bio section only. Never scans highlight circles or post grids."""
        if not bio_text:
            return None

        lines = bio_text.splitlines()
        # High confidence: lines explicitly accompanied by pin or location keywords
        pin_lines = [
            l for l in lines
            if any(marker in l for marker in ["📍", "📌", "location", "based in", "living in"])
        ]

        def match_tables(target_text: str) -> str | None:
            if not target_text:
                return None
            spaced = re.sub(r"[/|•·\n,–—~]+", " ", target_text)
            cleaned = EMOJI_PATTERN.sub(" ", spaced)
            tokens = [cls._clean_token(t) for t in cleaned.split() if cls._clean_token(t)]
            clean_sentence = " ".join(tokens)
            clean_lower = clean_sentence.lower()

            # Word boundary matching on Indian Cities
            for city_key, canonical in INDIAN_CITIES.items():
                if re.search(r"\b" + re.escape(city_key) + r"\b", clean_lower):
                    return canonical

            # Global Hubs (e.g., Chicago, London, Dubai)
            for glob_key, canonical in GLOBAL_LOCATIONS.items():
                if re.search(r"\b" + re.escape(glob_key) + r"\b", clean_lower):
                    return canonical

            # Indian States (e.g., Odisha, Maharashtra)
            for state_key, canonical in INDIAN_STATES.items():
                if re.search(r"\b" + re.escape(state_key) + r"\b", clean_lower):
                    return canonical

            # IATA Codes
            for code, canonical in IATA_AIRPORT_CODES.items():
                if re.search(r"\b" + re.escape(code) + r"\b", clean_sentence):
                    return canonical

            # Glued names (e.g. WestBengal)
            glued = re.sub(r"[^a-z]", "", clean_lower)
            for table in (INDIAN_CITIES, GLOBAL_LOCATIONS, INDIAN_STATES):
                for key, canonical in table.items():
                    if " " in key and key.replace(" ", "") in glued:
                        return canonical
            return None

        # Check pin lines first
        if pin_lines:
            pin_match = match_tables(" \n ".join(pin_lines))
            if pin_match:
                return pin_match

        # Otherwise check the rest of the bio lines
        return match_tables(bio_text)


class NicheClassifier:
    @staticmethod
    def detect(text: str, subtitle: str | None = None, name_tag: str | None = None) -> str | None:
        detected = set()
        combined_text = f"{subtitle or ''} \n {name_tag or ''} \n {text}".strip()
        if not combined_text:
            return None

        for category, pattern in NICHE_RULES.items():
            if re.search(pattern, combined_text, re.I):
                detected.add(category)

        if not detected:
            if subtitle and len(subtitle.strip()) > 3:
                return subtitle.strip().title()
            return None

        return ", ".join(sorted(detected))


def _email_candidates_from_lines(all_lines: list[str], username: str | None = None) -> list[tuple[int, str]]:
    candidates: list[tuple[int, str]] = []
    email_indicator_pattern = re.compile(r"(?:✉|📧|📩|email|mail|contact|collab|queries|pr)", re.I)

    for line in all_lines:
        has_indicator = bool(email_indicator_pattern.search(line))
        norm = re.sub(r"[|¦•·/\\]", " ", line)
        norm = re.sub(r"@\s+", "@", norm)

        for token in norm.split():
            if token.startswith("@"):
                continue

            tries = [(token, 0)]
            if "@" not in token:
                fixed = repair_missing_at(token)
                if fixed:
                    tries.append((fixed, 0))

            for cand, bonus in tries:
                e = EmailEngine.clean(cand, matched_username=username)
                if e:
                    score = (100 if has_indicator else 50) + bonus
                    if any(provider in e for provider in ["gmail.com", "yahoo.com", "outlook.com", "hotmail.com", "icloud.com"]):
                        score += 20
                    candidates.append((score, e))
                    break
    return candidates


_PROVIDER_WORDS = r"(?:gmail|googlemail|yahoo|outlook|hotmail|icloud|live|rediffmail|proton|protonmail)"


def _email_fallback(items: list[dict], username: str | None) -> list[tuple[int, str]]:
    """Retry provider punctuation repairs inside each OCR box."""
    texts = []
    for item in items:
        text = item["text"]
        text = re.sub(r"(?i)@\s*(" + _PROVIDER_WORDS + r")\s*[,\s]\s*(com|in)\b", r"@\1.\2", text)
        text = re.sub(r"(?i)@\s*(" + _PROVIDER_WORDS + r")(com)\b", r"@\1.\2", text)
        texts.append(text)

    # Preserve word and box boundaries so a nearby phrase cannot become part of an address.
    return [(max(1, score - 10), address)
            for score, address in _email_candidates_from_lines(texts, username=username)]


def _extract_from_boxes(boxes_data: list, full_w: int, full_h: int) -> dict:
    items = []
    for item in boxes_data:
        box, text, score = item[0], item[1].strip(), float(item[2])
        if not text or score < 0.25:
            continue
        xs = [float(p[0]) for p in box]
        ys = [float(p[1]) for p in box]
        x1, y1, x2, y2 = min(xs), min(ys), max(xs), max(ys)
        items.append({
            "text": text,
            "score": score,
            "x1": x1 / full_w, "y1": y1 / full_h,
            "x2": x2 / full_w, "y2": y2 / full_h,
            "cx": ((x1 + x2) / 2.0) / full_w,
            "cy": ((y1 + y2) / 2.0) / full_h,
            "h": max(1.0, y2 - y1) / full_h,
            "w": max(1.0, x2 - x1) / full_w,
        })

    filtered_items = [
        it for it in items
        if it["cy"] >= 0.045 and not re.fullmatch(r"\d{1,2}:\d{2}", it["text"].strip())
    ]

    button_y = 0.55
    action_buttons = [
        it["cy"] for it in filtered_items
        if it["text"].lower() in {"follow", "following", "message", "edit profile", "contact", "share profile", "subscribe"} and it["cy"] > 0.25
    ]
    if action_buttons:
        button_y = min(action_buttons) + 0.02

    # Bio section items strictly above action buttons
    profile_items = [it for it in filtered_items if it["cy"] <= button_y]

    # 1. USERNAME
    blocked = {"instagram", "threads", "follow", "message", "posts", "followers", "following"}
    username = None
    header_candidates = []

    for it in profile_items:
        if 0.048 <= it["cy"] <= 0.140:
            clean_line = re.sub(r"[<«‹>»…•·*✓✔]+", " ", it["text"])
            for tok in clean_line.split():
                t = re.sub(r"^[^a-zA-Z0-9_]+", "", tok)
                t = re.sub(r"[^a-zA-Z0-9_]+$", "", t)
                if len(t) >= 2 and HANDLE_RE.fullmatch(t) and re.search(r"[A-Za-z]", t) and t.lower() not in blocked:
                    header_candidates.append((it["score"], t.lower()))

    if header_candidates:
        header_candidates.sort(key=lambda x: x[0], reverse=True)
        username = header_candidates[0][1]

    # 2. STATS
    labels = {
        "post_count": (re.compile(r"^posts?$", re.I), re.compile(r"\bposts?\b", re.I)),
        "followers": (re.compile(r"^followers?$", re.I), re.compile(r"\bfollowers?\b", re.I)),
        "following": (re.compile(r"^following$", re.I), re.compile(r"\bfollowing\b", re.I)),
    }
    stats = {"post_count": None, "followers": None, "following": None}
    stats_cys = []

    for key, (exact, loose) in labels.items():
        exact_boxes = [x for x in profile_items if exact.fullmatch(x["text"].strip()) and 0.14 <= x["cy"] <= 0.35]
        if exact_boxes:
            label_box = min(exact_boxes, key=lambda x: x["cy"])
            stats_cys.append(label_box["cy"])
            number_candidates = []
            for it in profile_items:
                if it is label_box:
                    continue
                gap = label_box["cy"] - it["cy"]
                dx = abs(label_box["cx"] - it["cx"])
                if 0.005 <= gap <= 0.065 and dx <= 0.10 and NUM_ONLY_RE.fullmatch(it["text"].strip()):
                    c = parse_count(it["text"])
                    if c is not None:
                        number_candidates.append((dx + gap * 0.5, c))
            if number_candidates:
                stats[key] = min(number_candidates)[1]
                continue

        merged = [x for x in profile_items if loose.search(x["text"]) and 0.14 <= x["cy"] <= 0.35]
        for box in sorted(merged, key=lambda x: x["cy"]):
            m = COUNT_TOKEN_RE.search(box["text"])
            if m:
                c = parse_count(m.group(1))
                if c is not None:
                    stats[key] = c
                    stats_cys.append(box["cy"])
                    break

    min_stat_cy = min(stats_cys) if stats_cys else 0.22
    if sum(v is not None for v in stats.values()) < 2:
        stat_row_numbers = [
            it for it in profile_items
            if (min_stat_cy - 0.05) <= it["cy"] <= (min_stat_cy + 0.02) and NUM_ONLY_RE.fullmatch(it["text"].strip())
        ]
        stat_row_numbers.sort(key=lambda x: x["cx"])
        if len(stat_row_numbers) == 3:
            stats["post_count"] = parse_count(stat_row_numbers[0]["text"])
            stats["followers"] = parse_count(stat_row_numbers[1]["text"])
            stats["following"] = parse_count(stat_row_numbers[2]["text"])

    # 3. DISPLAY NAME (Max 2 words)
    name_candidates = []
    for it in profile_items:
        clean_text = it["text"].strip()
        if not (0.10 <= it["cy"] <= min_stat_cy - 0.012):
            continue
        if it["x1"] < 0.20 or it["score"] < 0.30:
            continue
        if len(clean_text) < 2 or len(clean_text) > 60:
            continue
        if NUM_ONLY_RE.fullmatch(clean_text) or re.search(r"@|https?://|\.com\b", clean_text, re.I):
            continue
        if not re.search(r"[A-Za-zÀ-ÿ]", clean_text):
            continue
        name_candidates.append((min_stat_cy - it["cy"], clean_text))

    raw_name = min(name_candidates)[1] if name_candidates else "UNKNOWN"
    full_name, extra_tag = clean_display_name(raw_name)

    category_subtitle = None
    sub_candidates = [
        it["text"].strip() for it in profile_items
        if (min_stat_cy + 0.02) <= it["cy"] <= (min_stat_cy + 0.08) and it["x1"] < 0.45
    ]
    for sub in sub_candidates:
        if any(cat in sub.lower() for cat in ["creator", "artist", "model", "blogger", "actor", "coach", "figure", "trainer", "athlete"]):
            category_subtitle = sub
            break

    # 4. BIO, EMAIL & LOCATION
    all_image_lines = [it["text"] for it in filtered_items]
    bio_lines = [it["text"] for it in profile_items]
    full_bio_text = " \n ".join(bio_lines)

    # Search email across all lines in the image (including Contact bottom modal)
    email_candidates = _email_candidates_from_lines(all_image_lines, username=username)
    if not email_candidates:
        # NEW (only runs when the normal scan found nothing): split/glued OCR emails
        email_candidates = _email_fallback(filtered_items, username)
    email = None
    if email_candidates:
        email_candidates.sort(key=lambda x: x[0], reverse=True)
        email = email_candidates[0][1]

    # LOCATION IS STRICTLY DETECTED FROM BIO ONLY (NEVER FROM HIGHLIGHTS OR REELS)
    location = GeoLocator.detect(full_bio_text)
    niche = NicheClassifier.detect(full_bio_text, category_subtitle, extra_tag)

    return {
        "email": email,
        "instagram_username": username,
        "full_name": full_name,
        "followers": stats["followers"],
        "following": stats["following"],
        "post_count": stats["post_count"],
        "location": location,
        "niche": niche,
        "bio": full_bio_text[:800],
    }


def _merge_missing(dst: dict, src: dict | None) -> dict:
    if not src:
        return dst
    for k in ("email", "instagram_username", "followers", "following", "post_count", "location", "niche"):
        if dst.get(k) is None:
            dst[k] = src.get(k)
    if (not dst.get("full_name")) or dst.get("full_name") == "UNKNOWN":
        dst["full_name"] = src.get("full_name") or dst.get("full_name")
    return dst


# ----------------------------------------------------------------- Multi-pass engine
def _blank_result() -> dict:
    return {
        "email": None, "instagram_username": None, "full_name": "UNKNOWN",
        "followers": None, "following": None, "post_count": None,
        "location": None, "niche": None, "bio": None,
    }


def _is_complete(d: dict | None) -> bool:
    return bool(
        d and d.get("email") and d.get("instagram_username")
        and d.get("followers") is not None
        and d.get("full_name") not in (None, "", "UNKNOWN")
    )


def _fill_missing(acc: dict, new: dict | None, email_only: bool = False) -> dict:
    """Extra passes only FILL gaps; they never overwrite values already found."""
    if not new:
        return acc
    if email_only:
        if not acc.get("email") and new.get("email"):
            acc["email"] = new["email"]
        return acc
    _merge_missing(acc, new)
    if not acc.get("bio") and new.get("bio"):
        acc["bio"] = new["bio"]
    return acc


def _prep_contrast(img: Image.Image, invert: bool) -> Image.Image:
    out = ImageOps.invert(img) if invert else img.copy()
    return ImageOps.autocontrast(out, cutoff=1)


def _prep_edge(img: Image.Image, invert: bool) -> Image.Image:
    out = ImageOps.invert(img) if invert else img.copy()
    out = out.filter(ImageFilter.UnsharpMask(radius=2, percent=150, threshold=2))
    return ImageOps.autocontrast(out)


def _prep_gray(img: Image.Image, invert: bool) -> Image.Image:
    out = ImageOps.grayscale(img)
    if invert:
        out = ImageOps.invert(out)
    return ImageEnhance.Contrast(out).enhance(2.0)


def _resize_to_width(img: Image.Image, width: int) -> tuple[Image.Image, float]:
    if img.width == width:
        return img.copy(), 1.0
    s = width / float(img.width)
    return img.resize((width, max(1, int(img.height * s))), Image.Resampling.LANCZOS), s


def multi_pass_20x_ocr(image_bytes: bytes, seq: int) -> dict:
    _tl.last_pass = None
    t0 = time.perf_counter()

    try:
        with Image.open(io.BytesIO(image_bytes)) as opened:
            base_img = ImageOps.exif_transpose(opened).convert("RGB")
    except Exception as exc:
        raise ValueError("Invalid image file.") from exc

    full_w, full_h = base_img.size

    # Maintain full frame so bottom Contact drawers are readable
    if full_w > TARGET_OCR_WIDTH:
        ocr_scale = TARGET_OCR_WIDTH / float(full_w)
        target_ocr_height = int(full_h * ocr_scale)
        work_img = base_img.resize((TARGET_OCR_WIDTH, target_ocr_height), Image.Resampling.LANCZOS)
    else:
        ocr_scale = 1.0
        work_img = base_img.copy()

    gray_stat = ImageOps.grayscale(work_img)
    mean_brightness = float(np.array(gray_stat).mean())
    is_dark_mode = mean_brightness < 120.0
    log.info("[JOB #%d] [STEP 2/5] [PREPROCESS] Mode: %s (Brightness: %.1f) | Scaled %dx%d -> %dx%d",
             seq, "DarkMode" if is_dark_mode else "LightMode", mean_brightness, full_w, full_h, work_img.width, work_img.height)

    def run_ocr_pass(img_to_run: Image.Image, scale: float, y_offset: float = 0.0) -> list | None:
        """Runs OCR and maps boxes back to FULL-FRAME original pixel coordinates."""
        buf = io.BytesIO()
        img_to_run.save(buf, format="JPEG", quality=90)
        payload = buf.getvalue()
        res = None
        for attempt in range(2):
            try:
                res, _ = get_engine()(payload)
                break
            except Exception:
                log.warning("[JOB #%d] OCR engine error (attempt %d), re-initialising engine", seq, attempt + 1, exc_info=True)
                _tl.engine = None
                gc.collect()
        if not res:
            return None
        return [
            ([[p[0] / scale, p[1] / scale + y_offset] for p in b], t, c)
            for b, t, c in res
        ]

    # ---------------- STANDARD PASSES (identical to the PC bot) ----------------
    # PASS 1: High Contrast
    log.info("[JOB #%d] [STEP 3/5] [OCR-20X] Executing Pass 1/3 (High Contrast Inversion)...", seq)
    pass1_img = ImageOps.invert(work_img) if is_dark_mode else work_img.copy()
    pass1_img = ImageOps.autocontrast(pass1_img, cutoff=1)
    res1 = run_ocr_pass(pass1_img, ocr_scale)
    data1 = _extract_from_boxes(res1, full_w, full_h) if res1 else None
    acc = data1
    passes_run = 1

    pass1_ok = bool(data1 and data1["email"] and data1["instagram_username"] and data1["followers"] is not None)
    if pass1_ok:
        log.info("[JOB #%d] [STEP 3/5] [OCR-20X] Pass 1 completed recovery in %.2fs", seq, time.perf_counter() - t0)
    else:
        # PASS 2: Edge Boost
        log.info("[JOB #%d] [STEP 3/5] [OCR-20X] Executing Pass 2/3 (Edge Boost Fallback)...", seq)
        pass2_img = ImageOps.invert(work_img) if is_dark_mode else work_img.copy()
        pass2_img = pass2_img.filter(ImageFilter.UnsharpMask(radius=2, percent=150, threshold=2))
        pass2_img = ImageOps.autocontrast(pass2_img)
        res2 = run_ocr_pass(pass2_img, ocr_scale)
        passes_run = 2
        data2 = None
        if res2:
            data2 = _merge_missing(_extract_from_boxes(res2, full_w, full_h), data1)
            acc = data2
        pass2_ok = bool(data2 and data2["email"] and data2["instagram_username"])
        if pass2_ok:
            log.info("[JOB #%d] [STEP 3/5] [OCR-20X] Pass 2 completed recovery in %.2fs", seq, time.perf_counter() - t0)
        else:
            # PASS 3: Deep Grayscale Fallback
            log.info("[JOB #%d] [STEP 3/5] [OCR-20X] Executing Pass 3/3 (Deep Grayscale Contrast)...", seq)
            pass3_img = ImageOps.grayscale(work_img)
            if is_dark_mode:
                pass3_img = ImageOps.invert(pass3_img)
            pass3_img = ImageEnhance.Contrast(pass3_img).enhance(2.0)
            res3 = run_ocr_pass(pass3_img, ocr_scale)
            passes_run = 3
            if res3:
                acc = _merge_missing(_extract_from_boxes(res3, full_w, full_h), data2 or data1)
            else:
                acc = data2 or data1

    # ---------------- EXTRA PASSES (only when something is still missing) ----------------
    if ENABLE_EXTRA_PASSES:
        acc = acc or _blank_result()
        bio_h = max(1, int(full_h * 0.62))
        bottom_y = int(full_h * 0.50)

        def build_bio_crop(prep, width=1440):
            crop = base_img.crop((0, 0, full_w, bio_h))
            img, s = _resize_to_width(crop, width)
            return prep(img, is_dark_mode), s, 0.0

        def build_full(prep, width, invert):
            img, s = _resize_to_width(base_img, width)
            return prep(img, invert), s, 0.0

        def build_bottom():
            crop = base_img.crop((0, bottom_y, full_w, full_h))
            img, s = _resize_to_width(crop, 1080)
            return _prep_contrast(img, is_dark_mode), s, float(bottom_y)

        extras = [
            ("bio-crop-2x",       lambda: build_bio_crop(_prep_contrast), False),
            ("hires-1080",        lambda: build_full(_prep_contrast, 1080, is_dark_mode), False),
            ("opposite-polarity", lambda: build_full(_prep_contrast, TARGET_OCR_WIDTH, not is_dark_mode), False),
            ("bio-crop-gray",     lambda: build_bio_crop(_prep_gray), False),
            ("hires-1440-edge",   lambda: build_full(_prep_edge, 1440, is_dark_mode), False),
            ("bottom-crop-email", build_bottom, True),
            ("raw-no-contrast",   lambda: (work_img.copy(), ocr_scale, 0.0), False),
        ]

        bio_tried = False
        for name, builder, email_only in extras:
            if _is_complete(acc) and (acc.get("location") or bio_tried):
                break
            if time.perf_counter() - t0 > MAX_OCR_SECONDS:
                log.warning("[JOB #%d] [OCR-EXTRA] Time budget %.0fs reached, stopping retries", seq, MAX_OCR_SECONDS)
                break
            if email_only and acc.get("email"):
                continue
            try:
                img, scale, y_off = builder()
                log.info("[JOB #%d] [OCR-EXTRA] Retry pass '%s' (email=%s name=%s location=%s)", seq, name,
                         bool(acc.get("email")), acc.get("full_name"), acc.get("location") or "none")
                res = run_ocr_pass(img, scale, y_off)
                passes_run += 1
                bio_tried = bio_tried or name.startswith("bio-crop")
                if res:
                    _fill_missing(acc, _extract_from_boxes(res, full_w, full_h), email_only=email_only)
            except Exception:
                log.warning("[JOB #%d] [OCR-EXTRA] Pass '%s' failed", seq, name, exc_info=True)
            finally:
                img = None
                gc.collect()

    _tl.last_pass = passes_run
    log.info("[JOB #%d] [OCR-DONE] passes=%d email=%s handle=%s name=%s location=%s total=%.2fs", seq, passes_run,
             (acc or {}).get("email") or "NONE", (acc or {}).get("instagram_username") or "none",
             (acc or {}).get("full_name"), (acc or {}).get("location") or "none", time.perf_counter() - t0)
    gc.collect()
    return acc or _blank_result()


def ocr_task(image_bytes: bytes, seq: int, contact_bytes: bytes | None = None) -> tuple[dict, int | None]:
    """Same signature as before plus an optional contact screenshot (email fallback, like the PC bot)."""
    data = multi_pass_20x_ocr(image_bytes, seq)
    used_pass = getattr(_tl, "last_pass", None)

    if contact_bytes and not data.get("email"):
        try:
            contact_data = multi_pass_20x_ocr(contact_bytes, seq)
            if contact_data.get("email"):
                data["email"] = contact_data["email"]
        except Exception:
            log.warning("[JOB #%d] Contact screenshot OCR failed", seq, exc_info=True)

    return data, used_pass
