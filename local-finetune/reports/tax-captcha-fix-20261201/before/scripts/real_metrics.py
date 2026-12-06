from rapidfuzz.distance import Levenshtein


def uppercase_ascii(text):
    return ''.join(c.upper() if 'a' <= c <= 'z' else c for c in text)


def summarize(rows):
    count = len(rows)
    raw_exact = sum(r['raw_prediction'] == r['truth'] for r in rows)
    exact = sum(uppercase_ascii(r['raw_prediction']) == r['truth'] for r in rows)
    accepted = sum(uppercase_ascii(r['raw_prediction']) == r['truth'] and r['status'] != 'needs_review' and bool(r['raw_prediction']) for r in rows)
    chars = sum(len(r['truth']) for r in rows)
    edits = sum(Levenshtein.distance(r['truth'], uppercase_ascii(r['raw_prediction'])) for r in rows)
    return dict(samples=count, raw_case_exact=raw_exact, uppercase_exact=exact,
                accepted_exact=accepted, accuracy=accepted/count if count else None,
                cer=edits/chars if chars else None, edits=edits, truth_characters=chars,
                needs_review=sum(r['status']=='needs_review' or not r['raw_prediction'] for r in rows))
