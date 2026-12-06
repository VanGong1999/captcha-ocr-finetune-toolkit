"""Unreviewed OCR drafts, character alignment and conservative color guesses."""
import cv2
import numpy as np


def ctc_spans(probabilities, characters, original_width, resized_width, padded_width=320):
    tokens = np.asarray(probabilities).argmax(axis=1)
    spans = []
    for t, token in enumerate(tokens):
        if token == 0:
            continue
        if t > 0 and tokens[t - 1] == token:
            spans[-1]['steps'].append(t)
            spans[-1]['probabilities'].append(float(probabilities[t, token]))
        else:
            raw = characters[int(token)]
            text = ''.join(c.upper() if 'a' <= c <= 'z' else c for c in raw)
            spans.append(dict(text=text, raw_text=raw, steps=[t], probabilities=[float(probabilities[t, token])]))
    for span in spans:
        x = (np.mean(span['steps']) + .5) * padded_width / len(tokens)
        span['center_x'] = float(np.clip(x * original_width / resized_width, 0, original_width - 1))
        span['confidence'] = float(np.mean(span.pop('probabilities')))
    return spans


def suggest_colors(image, spans):
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    h, s, v = [hsv[:, :, i] for i in range(3)]
    masks = {'red': ((h <= 12) | (h >= 165)) & (s >= 150) & (v >= 55),
             'blue': (h >= 90) & (h <= 135) & (s >= 150) & (v >= 55),
             'yellow': (h >= 15) & (h <= 40) & (s >= 150) & (v >= 70),
             'black': v <= 105}
    # Remove tiny isolated noise; colored text may have black outlines.
    for color, mask in masks.items():
        count, components, stats, _ = cv2.connectedComponentsWithStats(mask.astype('uint8'), 8)
        keep = np.zeros(count, dtype=bool)
        if count > 1:
            keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= 4
        masks[color] = keep[components]
    result = []
    width = image.shape[1]
    for i, span in enumerate(spans):
        center = span['center_x']
        left = 0 if i == 0 else (spans[i - 1]['center_x'] + center) / 2
        right = width if i + 1 == len(spans) else (center + spans[i + 1]['center_x']) / 2
        # A missing OCR character can leave a very wide interval: prefer pixels near this character.
        left, right = max(left, center - 12), min(right, center + 12)
        x0, x1 = max(0, int(left)), min(width, max(int(left) + 1, int(right) + 1))
        counts = {c: int(m[3:-3, x0:x1].sum()) for c, m in masks.items()}
        colored = sorted(['red', 'blue', 'yellow'], key=lambda c: counts[c], reverse=True)
        best = colored[0]
        total = sum(counts.values())
        if counts[best] >= 6 and counts[best] >= .12 * max(total, 1):
            choice = best
            confidence = counts[best] / max(sum(counts[c] for c in colored), 1)
            uncertain = confidence < .65 or counts[best] < 10
        else:
            choice = 'black'
            confidence = counts['black'] / max(total, 1)
            uncertain = counts['black'] < 8 or confidence < .65
        result.append(dict(color=choice, confidence=float(confidence), uncertain=bool(uncertain), pixel_counts=counts))
    return result


def review_draft(row, human, proposal):
    if human is not None:
        return dict(human)
    text = proposal.get('text', '') if proposal else ''
    colors = list(proposal.get('colors', [])) if proposal else []
    target = row['requested_colors'][0] if row.get('requested_colors') else 'black'
    return dict(id=row['id'], text=text, colors=colors, target_color=target,
                answer=''.join(c for c, col in zip(text, colors) if col == target),
                status='suggested' if proposal else 'unlabelled')
