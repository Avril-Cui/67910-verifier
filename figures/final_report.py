"""The two-pager figures, relabelled for writeup/final (its proposition and equation numbers).

  python3 figures/final_report.py

Writes writeup/final/fig_tractable.pdf, fig_lm.pdf, fig_lm_baselines.pdf and fig_growing_measured.pdf with the same
data and drawing code as figures/two_pager.py; only the names of the results change (Props. 5.1-5.3, Eq. (5)).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import two_pager as tp  # noqa: E402

tp.OUT = tp.HERE.parent / 'writeup' / 'final'
tp.NAMES.update(p1='Prop. 5.1', p2='Prop. 5.2', p3='Prop. 5.3', eq='Eq. (5)')
tp.tractable()
tp.lm_main()
tp.lm_baselines()
tp.growing_measured()
print(tp.OUT)
