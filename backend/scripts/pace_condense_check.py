"""Live check of pace condensing against the configured LLM, in several languages.

For each English case in tests/data/pace_condense_cases.json and each language:
  ok    the review must pass a version that drops only words the full ladder allows
  bad   the review must refuse a version that drops or changes content
  live  the line is condensed to 80% and the result is checked: refused, or accepted with every
        number (and, in Latin scripts, every listed name) still present
Usage: python pace_condense_check.py CASES.json [languages, default hu,es,de,hi]
The rates it prints say how far the automatic safeguard can be trusted; they are not a
judgement of how natural the condensed lines sound.
"""
import json
import sys

sys.path.insert(0, "/app")
from app.pipeline import quality  # noqa: E402

NAMES = {"hu": "Hungarian", "es": "Spanish", "de": "German", "hi": "Hindi"}


def translate(text, language):
    return quality.llm.chat([
        {"role": "system", "content": f"Translate the line into {NAMES.get(language, language)} for video dubbing, "
         "completely and faithfully, keeping every word's meaning including emphasis words. Return only the translation."},
        {"role": "user", "content": text}], temperature=0, max_tokens=512, timeout=60).strip().strip('"')


def main():
    cases = json.load(open(sys.argv[1]))["cases"]
    languages = (sys.argv[2] if len(sys.argv) > 2 else "hu,es,de,hi").split(",")
    allowed = quality.PACE_LADDER["full"]
    totals = {}
    for language in languages:
        t = totals[language] = dict(ok=0, ok_n=0, bad=0, bad_n=0, live_accepted=0, live_refused=0, live_broken=0,
                                    cut_when_nothing_to_cut=0)
        for case in cases:
            draft = translate(case["source"], language)
            if case["ok"] != case["source"]:
                wrong, rows = quality.condensation_refusals(case["source"], draft, translate(case["ok"], language), language)
                t["ok_n"] += 1; t["ok"] += not wrong
                if wrong:
                    print(f"  {language} {case['id']}: allowed version REFUSED: {wrong}")
            caught, rows = quality.condensation_refusals(case["source"], draft, translate(case["bad"], language), language)
            caught = bool(caught)
            t["bad_n"] += 1; t["bad"] += caught
            if not caught:
                print(f"  {language} {case['id']}: content drop PASSED: {rows}")
            try:
                text, dropped = quality.condense_for_pace(draft, case["source"], language, round(len(draft) * .8))
            except ValueError as exc:
                t["live_refused"] += 1
                print(f"  {language} {case['id']}: live refused ({str(exc)[:110]})")
                continue
            lost = [k for k in case["keep"] if (k.isdigit() or language != "hi") and k.casefold() not in text.casefold()]
            t["live_accepted"] += 1; t["live_broken"] += bool(lost)
            t["cut_when_nothing_to_cut"] += bool(case.get("nothing_to_cut") and any(r["category"] != "grammar" for r in dropped))
            print(f"  {language} {case['id']}: live {len(draft)}->{len(text)} chars, dropped "
                  f"{[r['text'] + ' (' + r['category'] + ')' for r in dropped]}" + (f" LOST {lost}" if lost else ""))
            print(f"      {draft}\n      {text}")
    for language, t in totals.items():
        print(f"SUMMARY {language}: allowed versions passed {t['ok']}/{t['ok_n']}, content drops caught {t['bad']}/{t['bad_n']}, "
              f"live accepted {t['live_accepted']} refused {t['live_refused']}, accepted but lost a name or number "
              f"{t['live_broken']}, cut something where nothing may be cut {t['cut_when_nothing_to_cut']}")


if __name__ == "__main__":
    main()
