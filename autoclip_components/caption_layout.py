"""AutoClip spatial line layout only; timing allocation functions excluded. See LICENSE."""
from __future__ import annotations

import re

from collections import defaultdict

from hashlib import sha256

from itertools import pairwise

CJK = re.compile(r'[\u3000-\u30ff\u31f0-\u31ff\u3400-\u9fff\uff00-\uffef]')

_HANGUL_SYLLABLE = re.compile(r'[\uac00-\ud7a3]')

ARABIC_DIACRITICS = re.compile(r'[\u064B-\u065F\u0670\u06D6-\u06DC\u06DF-\u06E4\u06E7-\u06E8\u06EA-\u06ED]')

CLAUSE = re.compile(r'(?:[^，。！？!?；;、,：:،؛؟۔]|(?<=\d)[,:：](?=\d))+[，。！？!?；;、,：:،؛؟۔]*')

NUMBER = re.compile(r'\d+(?:[,:：]\d+)+')

AFTER = set('的了着过地得们吗呢吧啊')

BEFORE = set('和与及在把被就而但又还也都让对从向为')

NO_LINE_START = frozenset('，。！？、；：,.!?;:،؛؟۔」』）)]}〉》】»')

NO_LINE_END = frozenset('「『（([〈《【«¿¡')

_KANA_NO_LINE_START = frozenset('ぁぃぅぇぉっゃゅょゎァィゥェォッャュョヮヵヶーゝゞヽヾ々')

_FUNCTION = frozenset({
    'a', 'an', 'the', 'of', 'to', 'and', 'or', 'in', 'on', 'for', 'at', 'by', 'as', 'from',
    'في', 'من', 'على', 'إلى', 'الى', 'عن', 'مع', 'أو', 'او', 'ثم', 'أن', 'ان', 'إن',
    'لا', 'ما', 'كل', 'هل', 'بل', 'قد', 'لم', 'لن', 'بين', 'حتى', 'منذ', 'لدى',
})

_SPEAKER_MARK = re.compile(r'^(?:>>\s*)+')

_FILLER = re.compile(r'(?i)(?<![A-Za-z])(?:uh+|um+|erm)(?![A-Za-z])')

_ROLE_PREFIX = re.compile(
    r'^(?:(?:主持人|嘉宾|采访者|记者|host|interviewer|guest|المضيف|الضيف|المحاور|المذيع|المتحدث)\s*[:：]\s*)+',
    re.IGNORECASE,
)

def _word_before(text: str, index: int) -> str:
    end = index
    while end > 0 and text[end - 1] == ' ':
        end -= 1
    start = end
    while start > 0 and not CJK.match(text[start - 1]) and (
        text[start - 1].isalnum() or text[start - 1] == "'" or bool(ARABIC_DIACRITICS.match(text[start - 1]))
    ):
        start -= 1
    return ARABIC_DIACRITICS.sub('', text[start:end]).lower()

def width(text: str) -> float:
    return sum(
        0.0 if ARABIC_DIACRITICS.match(ch) else
        1 if CJK.match(ch) or _HANGUL_SYLLABLE.match(ch) else 0.55
        for ch in text
    )

def _out_of_number(text: str, cut: int, limit: float) -> int:
    """`cut`, moved out of a number it lands in: to an end of the number when that fits a line, else after a separator."""
    for number in NUMBER.finditer(text):
        if number.start() < cut < number.end():
            start = number.start()
            while start and text[start - 1] in NO_LINE_END:
                start -= 1
            if width(text[start:number.end()]) <= limit:
                # A clause that opens with the number keeps it and breaks after it, like any token without a joint.
                return start or number.end()
            separators = [m.end() for m in re.finditer('[,:：]', text[:cut]) if m.start() > number.start()]
            return separators[-1] if separators else cut
    return cut

def _cut(text: str, limit: float) -> int:
    """Where to cut a clause wider than `limit`: the latest natural joint that still fits."""
    best, best_rank, acc = None, None, 0.0
    for i, ch in enumerate(text[:-1]):
        acc += width(ch)
        if acc > limit:
            break
        nxt = text[i + 1]
        if nxt in NO_LINE_START or nxt in _KANA_NO_LINE_START or ch in NO_LINE_END:
            continue
        if ch == ' ':
            rank = 5 if _word_before(text, i) in _FUNCTION else 0
        elif ch in AFTER or nxt in BEFORE:
            rank = 1
        elif CJK.match(ch) and CJK.match(nxt):
            rank = 3
        else:
            continue
        # Prefer better joints; among equals, the one that fills the line most.
        if best_rank is None or rank < best_rank or (rank == best_rank and acc >= limit * 0.5):
            best, best_rank = i + 1, rank
    if best is not None:
        # Full-width digits and the full-width colon count as CJK, so a joint can fall inside a number.
        return _out_of_number(text, best, limit)
    acc = 0.0
    for i, ch in enumerate(text):
        acc += width(ch)
        if acc > limit:
            return _out_of_number(text, max(1, i), limit)
    return len(text)

def lines_for(text: str, line_limit: float) -> list[str]:
    pieces = []
    for clause in CLAUSE.findall(text.strip()) or [text.strip()]:
        clause = clause.strip()
        while clause and width(clause) > line_limit:
            cut = _cut(clause, line_limit)
            pieces.append(clause[:cut].strip())
            clause = clause[cut:].strip()
        if clause:
            pieces.append(clause)
    lines = []
    for piece in pieces:
        joiner = ' ' if lines and not CJK.match(lines[-1][-1:] or ' ') and not CJK.match(piece[:1]) else ''
        if lines and width(lines[-1] + joiner + piece) <= line_limit:
            lines[-1] = lines[-1] + joiner + piece
        else:
            lines.append(piece)
    return _avoid_orphan(_kinsoku([line for line in lines if line], line_limit), line_limit)

def _kinsoku(lines: list[str], line_limit: float) -> list[str]:
    """Move a closer onto the previous line, and an opener onto the next, when it still fits."""
    out = [line for line in lines if line]
    index = 1
    while index < len(out):
        line = out[index]
        if line and line[0] in NO_LINE_START:
            take = 0
            while take < len(line) and line[take] in NO_LINE_START:
                take += 1
            chunk = line[:take]
            if width(out[index - 1] + chunk) <= line_limit + 1e-6:
                out[index - 1] += chunk
                out[index] = line[take:]
                if not out[index]:
                    out.pop(index)
                    continue
                continue
        if out[index - 1] and out[index - 1][-1] in NO_LINE_END:
            opener = out[index - 1][-1]
            if width(opener + out[index]) <= line_limit + 1e-6:
                out[index - 1] = out[index - 1][:-1]
                out[index] = opener + out[index]
                if not out[index - 1]:
                    out.pop(index - 1)
                    continue
                continue
        index += 1
    return [line for line in out if line]

def _avoid_orphan(lines: list[str], line_limit: float) -> list[str]:
    """A one-word English/Arabic tail joins a word from the line above when both still fit."""
    if len(lines) < 2:
        return lines
    out = list(lines)
    last_words = out[-1].split()
    prev_words = out[-2].split()
    if len(last_words) != 1 or CJK.match(last_words[0][:1] or '') or len(prev_words) < 2:
        return out
    new_prev = ' '.join(prev_words[:-1])
    new_last = f'{prev_words[-1]} {out[-1].strip()}'.strip()
    if width(new_prev) <= line_limit + 1e-6 and width(new_last) <= line_limit + 1e-6:
        out[-2] = new_prev
        out[-1] = new_last
    return out
