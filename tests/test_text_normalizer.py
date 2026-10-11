"""
Tests for ZEYN_AI Universal Text Normalizer.
Verifies spelling correction, phonetic typo resolution, slang expansion,
conversational symbols (@, &, +, w/, w/o, ~), and grammatical shorthand.
"""

from src.zeyn.intelligence.text_normalizer import TextNormalizer


def test_symbol_normalization():
    # '@' symbol before times or words
    assert "at 9am" in TextNormalizer.normalize("meet @ 9am")
    assert "at 10:30" in TextNormalizer.normalize("meet @10:30")
    
    # Preserves email address '@' intact
    norm = TextNormalizer.normalize("send mail to test.user@gmail.com @ 9am")
    assert "test.user@gmail.com" in norm
    assert "at 9am" in norm

    # 'w/' and 'w/o'
    assert "with rahul" in TextNormalizer.normalize("meeting w/ rahul")
    assert "without delays" in TextNormalizer.normalize("dispatch w/o delays")

    # '&' and '+'
    assert "and" in TextNormalizer.normalize("rahul & priya")
    assert "and" in TextNormalizer.normalize("demo + sync")

    # '~'
    assert "around 15" in TextNormalizer.normalize("delay ~15 mins")


def test_slang_and_abbreviation_expansion():
    norm = TextNormalizer.normalize("pls send msg to team asap wrt project info")
    assert "please" in norm
    assert "message" in norm
    assert "as soon as possible" in norm
    assert "with respect to" in norm
    assert "information" in norm

    norm2 = TextNormalizer.normalize("thx u r the best")
    assert "thanks" in norm2
    assert "you" in norm2
    assert "are" in norm2


def test_typos_and_spelling_mistakes():
    # Scheduling & Calendar
    norm = TextNormalizer.normalize("shedule calander meting presetation appoinment")
    assert "schedule" in norm
    assert "calendar" in norm
    assert "meeting" in norm
    assert "presentation" in norm
    assert "appointment" in norm

    # Communication & Typos
    norm2 = TextNormalizer.normalize("emai maill regading holidy recieved immidiatly")
    assert "email" in norm2
    assert "mail" in norm2
    assert "regarding" in norm2
    assert "holiday" in norm2
    assert "received" in norm2
    assert "immediately" in norm2

    # Temporal typos
    norm3 = TextNormalizer.normalize("tommoow tomoorow tmrw 2moro yday tonite 2nite")
    assert norm3.count("tomorrow") >= 4
    assert "yesterday" in norm3
    assert norm3.count("tonight") >= 2


def test_grammatical_shorthand():
    norm = TextNormalizer.normalize("holiday due heavy rain")
    assert "due to heavy rain" in norm

    norm2 = TextNormalizer.normalize("meeting because heavy rain")
    assert "because of heavy rain" in norm2
