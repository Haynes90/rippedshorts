"""Pinned AutoClip caption grouping; measured timestamps only. See LICENSE."""
def _chunks(words, max_words=3, max_chars=18):
    chunks, current = [], []
    for word in words:
        chars = sum(len(w[2]) + 1 for w in current) + len(word[2])
        if current and (len(current) >= max_words or chars > max_chars or current[-1][2][-1:] in '.?!,;:'):
            chunks.append(current)
            current = []
        current.append(word)
    return chunks + ([current] if current else [])


def _esc(text: str) -> str:
    return text.replace('\\', '＼').replace('{', '（').replace('}', '）').replace('\n', ' ')
