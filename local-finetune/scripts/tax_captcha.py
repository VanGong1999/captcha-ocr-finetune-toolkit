"""Tax captcha question modes; literal character colors stay unchanged."""
import re

COLORS = ('black', 'red', 'blue', 'yellow')
MODES = ('all',) + COLORS


def parse_prompt(prompt):
    if not isinstance(prompt, str):
        raise ValueError('Captcha prompt must be text')
    text = re.sub(r'\s+', '', prompt)
    if text in ('请输入验证码文字', '请输入验证码图片中文字'):
        return 'all'
    match = re.fullmatch(r'请输入(?:验证码图片中)?(红色|蓝色|黄色|黑色)文字', text)
    if match:
        return {'红色':'red', '蓝色':'blue', '黄色':'yellow', '黑色':'black'}[match[1]]
    raise ValueError('Unknown captcha prompt; human review required: ' + text)


def answer_for(text, colors, mode):
    if mode not in MODES or len(text) != len(colors) or any(c not in COLORS for c in colors):
        raise ValueError('Invalid target mode or per-character colors')
    return text if mode == 'all' else ''.join(c for c, color in zip(text, colors) if color == mode)


def requested_mode(row):
    """Explicit metadata wins; the old tax collector's black channel meant ALL.

    Literal black in new records must be explicit requested_modes=['black'].
    This resolver is for question metadata, never human character colors.
    """
    modes = row.get('requested_modes')
    if not modes:
        legacy = row.get('requested_colors') or ['black']
        modes = ['all' if c == 'black' else c for c in legacy]
    if modes[0] not in MODES:
        raise ValueError('Unsupported requested mode')
    return modes[0]
