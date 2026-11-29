"""Copy each slide's script from SCRIPT.md into the matching speaker note in index.html.

  python3 writeup/presentation/sync_notes.py

Section k of SCRIPT.md ("## k · ...") replaces the k-th <aside class="notes"> in index.html. Backup notes are untouched.
"""
import html
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
script = (HERE / 'SCRIPT.md').read_text()
page = (HERE / 'index.html').read_text()

sections = re.findall(r'^## (\d+) · .*?\n(.*?)(?=^## |^---|\Z)', script, re.S | re.M)
texts = {int(k): ' '.join(body.split()) for k, body in sections}
notes = list(re.finditer(r'<aside class="notes">(.*?)</aside>', page, re.S))

out, last = [], 0
for i, m in enumerate(notes, start=1):
    if i in texts:
        out += [page[last:m.start(1)], html.escape(texts[i], quote=False)]
        last = m.end(1)
out.append(page[last:])
(HERE / 'index.html').write_text(''.join(out))
words = sum(len(t.split()) for t in texts.values())
print(f'synced {len(texts)} notes, {words} words, about {words / 150:.1f} min at 150 wpm')
