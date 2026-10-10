"""Recognition coverage differs from the pinned forced aligner's coverage."""
import os

APPROVED = {'en': 'English', 'es': 'Spanish'}
CANDIDATES = {'fr': 'French', 'de': 'German', 'pt': 'Portuguese',
              'ja': 'Japanese', 'zh': 'Chinese', 'hi': 'Hindi', 'ko': 'Korean'}
ALIGNABLE = frozenset({'en', 'es', 'fr', 'de', 'pt', 'ja', 'zh', 'ko'})


def language_config(code):
    codes = {p.strip() for p in os.environ.get('SPEECH_QC_EXPERIMENTAL_LANGUAGES', '').split(',') if p.strip()}
    if codes - CANDIDATES.keys():
        raise ValueError('Unknown experimental speech QC language')
    enabled = {**APPROVED, **{c: CANDIDATES[c] for c in codes}}
    if code not in enabled:
        raise ValueError('Unsupported speech QC language')
    return enabled[code], code in ALIGNABLE
