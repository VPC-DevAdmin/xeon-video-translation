"""English product names the recognizer wrote in the listener's own script still count as said."""
from app.config import settings
from app.pipeline import speech_candidates as sc

SCRIPT = ("Dell ನಿಂದ XE ಎಪ್ಪತ್ತೇಳು ನಲವತ್ತು ಸರ್ವರ್‌ನ್ನು 8 RTX Pro 6000 Blackwell Server Edition GPU ಗಳು ಮತ್ತು "
          "Intel Xeon ಪ್ರೊಸೆಸರ್‌ಗಳೊಂದಿಗೆ ಖರೀದಿಸಲು ಬಯಸುತ್ತೇನೆ.")
# What Whisper wrote for a take of that line: every name in Kannada letters.
HEARD = ("ಡೆಲ್ ನಿಂದ ಎಕ್ಸಿ ಎಪ್ಪತ್ತೇಳು ನಲವತ್ತು ಸರ್ವರ್ನು ಎಂಟು ಆರ್ಟಿಎಕ್ಸ್ ಪ್ರೋ ಆರು ಸಾವಿರ ಬ್ಲಾಕ್ವೆಲ್ ಸರ್ವರ್ ಎಡಿಶನ್ ಜಿಪಿಯುಗಳು ಮತ್ತು "
         "ಇಂಟೆಲ್ ಜಿಯಾನ್ ಪ್ರೊಸೆಸರ್ಗಳೊಂದಿಗೆ ಖರೀದಿಸಲು ಬಯಸುತ್ತೇನೆ")
NEEDED = settings.tts_near_match_ratio_single


def _without_names(expected, heard, language):
    kept = sc._names_ratio
    sc._names_ratio = lambda *_: 0.0
    try:
        return sc.closeness(expected, heard, language)
    finally:
        sc._names_ratio = kept


def test_names_heard_in_kannada_letters_pass():
    assert _without_names(SCRIPT, HEARD, "kn") < NEEDED
    assert sc.closeness(SCRIPT, HEARD, "kn") >= NEEDED


def test_a_number_the_script_does_not_have_is_not_rescued():
    wrong = HEARD.replace("ಎಪ್ಪತ್ತೇಳು ನಲವತ್ತು", "7240")
    assert sc._names_ratio(SCRIPT, wrong, "kn") == 0.0
    right = HEARD.replace("ಎಪ್ಪತ್ತೇಳು ನಲವತ್ತು", "7740")
    assert sc._names_ratio(SCRIPT, right, "kn") >= NEEDED


def test_missing_half_the_line_still_fails():
    assert sc.closeness(SCRIPT, HEARD[:len(HEARD) // 2], "kn") < NEEDED


def test_lines_without_names_compare_as_before():
    script = "ಈ ವ್ಯವಸ್ಥೆಗಳು ಅದ್ಭುತ ಸಾಮರ್ಥ್ಯ ಹೊಂದಿವೆ ಮತ್ತು ಶಕ್ತಿ ದಕ್ಷತೆಯಲ್ಲಿ ಉತ್ತಮವಾಗಿದೆ."
    heard = "ಈ ವ್ಯವಸ್ತೆಗಳು ಅದ್ಬುತ ಸಾಮರ್ಥ್ಯ ಹೊಂದಿವೆ ಮತ್ತು ಶಕ್ತಿ ದಕ್ಷತೆಯಲ್ಲಿ ಉತ್ತಮವಾಗಿದೆ"
    assert sc._names_ratio(script, heard, "kn") == 0.0
    assert sc.closeness(script, heard, "kn") == _without_names(script, heard, "kn")


def test_a_name_is_found_once_and_in_order():
    assert sc._names_as_written("Intel Xeon", "nan tel imtel jiyan").split() == "nan tel intel xeon".split()
    assert sc._names_as_written("Pro", "prosesr") == "prosesr"
