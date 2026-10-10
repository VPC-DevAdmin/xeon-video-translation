"""Explicit opt-in for languages awaiting our voice and timing acceptance tests."""
import os

APPROVED = {'en': 'English', 'es': 'Spanish'}
CANDIDATES = {'fr': 'French', 'de': 'German', 'pt': 'Portuguese',
              'ja': 'Japanese', 'zh': 'Chinese', 'hi': 'Hindi', 'ko': 'Korean'}


def enabled_languages(value=None):
    value = os.environ.get('MOSS_EXPERIMENTAL_LANGUAGES', '') if value is None else value
    codes = {part.strip() for part in value.split(',') if part.strip()}
    unknown = codes - CANDIDATES.keys()
    if unknown:
        raise ValueError(f'Unknown experimental MOSS languages: {sorted(unknown)}')
    return {**APPROVED, **{code: CANDIDATES[code] for code in sorted(codes)}}


LANGUAGES = enabled_languages()
