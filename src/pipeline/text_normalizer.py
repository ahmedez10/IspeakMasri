"""Egyptian Arabic text normalizer for TTS training and inference.

Expands numbers, dates, times, currencies, and percentages into natural
spoken Egyptian Arabic while preserving Egyptian dialect vocabulary and
Latin/English words (supported by MTLTokenizer).
"""

from __future__ import annotations

import re
from unicodedata import normalize as unicode_normalize

# Map Eastern Arabic / Persian digits to Western ASCII digits
_DIGIT_TRANS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")

_ONES = {
    0: "صفر",
    1: "واحد",
    2: "اتنين",
    3: "تلاتة",
    4: "أربعة",
    5: "خمسة",
    6: "ستة",
    7: "سبعة",
    8: "تمانية",
    9: "تسعة",
}

_TEENS = {
    10: "عشرة",
    11: "حداشر",
    12: "اتناشر",
    13: "تلاتاشر",
    14: "أربعتاشر",
    15: "خمستاشر",
    16: "ستاشر",
    17: "سبعتاشر",
    18: "تمنتاشر",
    19: "تسعتاشر",
}

_TENS = {
    20: "عشرين",
    30: "تلاتين",
    40: "أربعين",
    50: "خمسين",
    60: "ستين",
    70: "سبعين",
    80: "تمانين",
    90: "تسعين",
}

_HUNDREDS = {
    100: "مية",
    200: "ميتين",
    300: "تلتمية",
    400: "ربعمية",
    500: "خمسمية",
    600: "ستمية",
    700: "سبعمية",
    800: "تمنمية",
    900: "تسعمية",
}

_MONTHS_EG = {
    1: "يناير",
    2: "فبراير",
    3: "مارس",
    4: "أبريل",
    5: "مايو",
    6: "يونيو",
    7: "يوليو",
    8: "أغسطس",
    9: "سبتمبر",
    10: "أكتوبر",
    11: "نوفمبر",
    12: "ديسمبر",
}

_CURRENCIES = {
    "ج.م": ("جنيه", "جنيه"),
    "جنيه": ("جنيه", "جنيه"),
    "egp": ("جنيه", "جنيه"),
    "usd": ("دولار", "دولار"),
    "$": ("دولار", "دولار"),
    "دولار": ("دولار", "دولار"),
    "eur": ("يورو", "يورو"),
    "€": ("يورو", "يورو"),
    "يورو": ("يورو", "يورو"),
    "sar": ("ريال", "ريال"),
    "ريال": ("ريال", "ريال"),
    "£": ("جنيه إسترليني", "جنيه إسترليني"),
}


def int_to_egyptian(n: int) -> str:
    """Convert an integer (-999_999_999..999_999_999) to spoken Egyptian Arabic."""
    if n < 0:
        return f"سالب {int_to_egyptian(-n)}"
    if n == 0:
        return _ONES[0]
    if n < 10:
        return _ONES[n]
    if n < 20:
        return _TEENS[n]
    if n < 100:
        tens, ones = divmod(n, 10)
        if ones == 0:
            return _TENS[tens * 10]
        return f"{_ONES[ones]} و{_TENS[tens * 10]}"
    if n < 1000:
        hundreds, rem = divmod(n, 100)
        h_word = _HUNDREDS[hundreds * 100]
        if rem == 0:
            return h_word
        return f"{h_word} و{int_to_egyptian(rem)}"
    if n < 1_000_000:
        thousands, rem = divmod(n, 1000)
        if thousands == 1:
            t_word = "ألف"
        elif thousands == 2:
            t_word = "ألفين"
        elif 3 <= thousands <= 10:
            t_word = f"{int_to_egyptian(thousands)} آلاف"
        else:
            t_word = f"{int_to_egyptian(thousands)} ألف"
        if rem == 0:
            return t_word
        return f"{t_word} و{int_to_egyptian(rem)}"
    if n < 1_000_000_000:
        millions, rem = divmod(n, 1_000_000)
        if millions == 1:
            m_word = "مليون"
        elif millions == 2:
            m_word = "مليونين"
        elif 3 <= millions <= 10:
            m_word = f"{int_to_egyptian(millions)} ملايين"
        else:
            m_word = f"{int_to_egyptian(millions)} مليون"
        if rem == 0:
            return m_word
        return f"{m_word} و{int_to_egyptian(rem)}"
    return " ".join(_ONES[int(d)] for d in str(n))


def number_to_egyptian(num_str: str) -> str:
    """Convert an integer or decimal string to spoken Egyptian Arabic."""
    num_str = num_str.replace(",", "").strip()
    if "." in num_str:
        int_part, dec_part = num_str.split(".", 1)
        int_val = int(int_part) if int_part else 0
        int_words = int_to_egyptian(int_val)
        if dec_part.lstrip("0") == "":
            return int_words
        if len(dec_part) <= 2:
            dec_words = int_to_egyptian(int(dec_part))
        else:
            dec_words = " ".join(_ONES[int(d)] for d in dec_part)
        return f"{int_words} فاصلة {dec_words}"
    return int_to_egyptian(int(num_str))


def _replace_date(match: re.Match) -> str:
    a, b, c = int(match.group(1)), int(match.group(2)), int(match.group(3))
    # Support YYYY/MM/DD or DD/MM/YYYY
    if a > 1000:
        year, month, day = a, b, c
    else:
        day, month, year = a, b, c
    if not (1 <= month <= 12 and 1 <= day <= 31):
        return f"{int_to_egyptian(a)} {int_to_egyptian(b)} {int_to_egyptian(c)}"
    day_word = "أول" if day == 1 else int_to_egyptian(day)
    month_word = _MONTHS_EG[month]
    year_word = int_to_egyptian(year)
    return f"{day_word} {month_word} {year_word}"


def _replace_time(match: re.Match) -> str:
    hour = int(match.group(1))
    minute = int(match.group(2))
    if hour > 23 or minute > 59:
        return f"{int_to_egyptian(hour)} و{int_to_egyptian(minute)}"
    suffix = ""
    if hour == 0:
        hour_12 = 12
        suffix = " بالليل"
    elif hour < 12:
        hour_12 = hour
        suffix = " الصبح"
    elif hour == 12:
        hour_12 = 12
        suffix = " الضهر"
    else:
        hour_12 = hour - 12
        suffix = " بليل" if hour >= 19 else " العصر"

    hour_word = "واحدة" if hour_12 == 1 else int_to_egyptian(hour_12)
    if minute == 0:
        return f"الساعة {hour_word}{suffix}"
    if minute == 15:
        return f"الساعة {hour_word} وربع{suffix}"
    if minute == 30:
        return f"الساعة {hour_word} ونص{suffix}"
    if minute == 45:
        next_h = 1 if hour_12 == 12 else hour_12 + 1
        next_word = "واحدة" if next_h == 1 else int_to_egyptian(next_h)
        return f"الساعة {next_word} إلا ربع{suffix}"
    return f"الساعة {hour_word} و{int_to_egyptian(minute)} دقيقة{suffix}"


def _replace_currency_prefix(match: re.Match) -> str:
    sym = match.group(1).lower()
    num_str = match.group(2)
    unit = _CURRENCIES.get(sym, ("", ""))[0]
    return f"{number_to_egyptian(num_str)} {unit}".strip()


def _replace_currency_suffix(match: re.Match) -> str:
    num_str = match.group(1)
    unit_raw = match.group(2).lower()
    unit = _CURRENCIES.get(unit_raw, (match.group(2), match.group(2)))[0]
    return f"{number_to_egyptian(num_str)} {unit}".strip()


def normalize_egyptian_text(text: str) -> str:
    """Normalize Egyptian Arabic text for TTS training and inference.

    Preserves Egyptian dialectal wording and English words while normalizing:
    - Eastern Arabic/Persian digits -> Western -> spoken Egyptian Arabic
    - Dates (DD/MM/YYYY, YYYY-MM-DD)
    - Times (HH:MM)
    - Currency (ج.م, جنيه, $, USD, EGP, SAR, EUR, ريال, دولار, يورو)
    - Percentages (% / ٪)
    - Standalone numbers and ranges (e.g., 20-20-20)
    - Punctuation and whitespace
    """
    if not text:
        return ""

    text = unicode_normalize("NFKC", text)
    # Strip Arabic tatweel (kashida)
    text = text.replace("\u0640", "")
    # Convert Eastern Arabic / Persian digits to ASCII
    text = text.translate(_DIGIT_TRANS)

    # 1. Dates: DD/MM/YYYY, DD-MM-YYYY, YYYY-MM-DD, YYYY/MM/DD
    text = re.sub(
        r"\b(\d{1,4})[/-](\d{1,2})[/-](\d{2,4})\b",
        _replace_date,
        text,
    )

    # 2. Times: HH:MM
    text = re.sub(r"\b(\d{1,2}):(\d{2})\b", _replace_time, text)

    # 3. Currency prefix ($50, €20, £10)
    text = re.sub(
        r"([$€£])\s*(\d+(?:[.,]\d+)?)",
        _replace_currency_prefix,
        text,
    )

    # 4. Currency suffix (100 ج.م, 50 جنيه, 20 EGP, 10 USD, 30 دولار, 50 ريال, 40 يورو)
    text = re.sub(
        r"(\d+(?:,\d{3})*(?:\.\d+)?)\s*(ج\.م|جنيه|دولار|ريال|يورو|EGP|USD|EUR|SAR)\b",
        _replace_currency_suffix,
        text,
        flags=re.IGNORECASE,
    )

    # 5. Percentages (50%, 12.5٪)
    text = re.sub(
        r"(\d+(?:,\d{3})*(?:\.\d+)?)\s*[%٪]",
        lambda m: f"{number_to_egyptian(m.group(1))} في المية",
        text,
    )

    # 6. Hyphenated numeric sequences like 20-20-20 -> "عشرين عشرين عشرين"
    text = re.sub(
        r"(?<=\d)-(?=\d)",
        " ",
        text,
    )

    # 7. Remaining numbers (with optional comma thousands and decimal point)
    text = re.sub(
        r"\b\d+(?:,\d{3})*(?:\.\d+)?\b",
        lambda m: number_to_egyptian(m.group(0)),
        text,
    )

    # 8. Normalize punctuation cleanly without breaking Arabic question mark / comma
    punc_map = [
        ("...", ", "),
        ("…", ", "),
        ("؛", ", "),
        (";", ", "),
        ("،", ", "),
        ("؟", "?"),
        ("—", " - "),
        ("–", " - "),
        ("“", '"'),
        ("”", '"'),
        ("‘", "'"),
        ("’", "'"),
    ]
    for old, new in punc_map:
        text = text.replace(old, new)

    # Collapse whitespace
    text = " ".join(text.split()).strip()
    return text
