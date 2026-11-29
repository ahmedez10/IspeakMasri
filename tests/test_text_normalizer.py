"""Unit tests for Egyptian Arabic text normalizer."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from pipeline.text_normalizer import (
    int_to_egyptian,
    normalize_egyptian_text,
    number_to_egyptian,
)


def test_egyptian_numbers():
    assert int_to_egyptian(0) == "صفر"
    assert int_to_egyptian(2) == "اتنين"
    assert int_to_egyptian(3) == "تلاتة"
    assert int_to_egyptian(8) == "تمانية"
    assert int_to_egyptian(12) == "اتناشر"
    assert int_to_egyptian(25) == "خمسة وعشرين"
    assert int_to_egyptian(100) == "مية"
    assert int_to_egyptian(200) == "ميتين"
    assert int_to_egyptian(1999) == "ألف وتسعمية وتسعة وتسعين"
    assert number_to_egyptian("3.5") == "تلاتة فاصلة خمسة"


def test_eastern_arabic_digits_and_percentages():
    out = normalize_egyptian_text("الخصم ٢٥% النهارده")
    assert "خمسة وعشرين في المية" in out
    assert "النهارده" in out


def test_dates_and_times():
    date_out = normalize_egyptian_text("الميعاد يوم 15/03/2026")
    assert "خمستاشر مارس ألفين وستة وعشرين" in date_out

    time_half = normalize_egyptian_text("هنتقابل الساعة 14:30")
    assert "اتنين ونص" in time_half

    time_quarter_to = normalize_egyptian_text("القطر 8:45")
    assert "تسعة إلا ربع" in time_quarter_to


def test_currency_and_code_switching():
    out1 = normalize_egyptian_text("السعر 150 ج.م بس")
    assert "مية وخمسين جنيه" in out1

    out2 = normalize_egyptian_text("اشتراك الـ API بـ $20 في الشهر")
    assert "API" in out2
    assert "عشرين دولار" in out2


def test_preserves_egyptian_dialect_and_punctuation():
    raw = "إزيك يا باشا؟ عايزين نشوف الموضوع ده دلوقتي..."
    norm = normalize_egyptian_text(raw)
    for word in ("إزيك", "يا", "باشا", "عايزين", "نشوف", "الموضوع", "ده", "دلوقتي"):
        assert word in norm
    assert "?" in norm


def test_hyphenated_numbers_from_niletts():
    out = normalize_egyptian_text("قاعدة اسمها 20-20-20 بالزبط")
    assert out == "قاعدة اسمها عشرين عشرين عشرين بالزبط"
