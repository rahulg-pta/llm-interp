"""The cost chart in WRITEUP.md (cost.png). From the repo root: uv run python src/speedrun/cost_chart.py"""

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

rows = [  # label, $, measured?
    ('Baseline: A100, 492M tokens', 0.70, True),
    ('Same tokens: H100 + compile', 0.41, False),
    ('New recipe: 200M tokens', 0.27, True),
    ('Final: 180M tokens', 0.19, True),
]
BLUE, TXT, TXT2, GRID = '#257de0', '#191919', '#666666', '#e6e6e6'
fig, ax = plt.subplots(figsize=(4.4, 3.0), dpi=300)
fig.patch.set_facecolor('white')
ys = list(range(len(rows)))[::-1]
h = 0.42
for y, (lab, v, meas) in zip(ys, rows):
    ax.barh(y, v, height=h, color=BLUE if meas else 'white', edgecolor=BLUE, linewidth=1.2,
            hatch=None if meas else '////')
    ax.text(v + 0.012, y, f'${v:.2f}' if meas else f'≈${v:.2f}', va='center', ha='left',
            fontsize=8.5, color=TXT, fontweight='bold' if lab.startswith('Final') else 'normal')
    ax.text(0, y + h / 2 + 0.08, lab, va='bottom', ha='left', fontsize=7.5, color=TXT2)
ax.set_xlim(0, 0.82)
ax.set_ylim(-0.6, len(rows) - 0.25)
ax.set_yticks([])
ax.xaxis.set_major_formatter(lambda x, _: f'${x:.1f}')
ax.tick_params(axis='x', colors=TXT2, labelsize=7, length=0)
ax.grid(axis='x', color=GRID, linewidth=0.6)
ax.set_axisbelow(True)
for s in ax.spines.values():
    s.set_visible(False)
ax.axvline(0, color='#bdbdbd', linewidth=0.8)
fig.suptitle('Cost of one TinyStories run that reaches the baseline val loss', x=0.03, ha='left',
             fontsize=8.8, color=TXT, y=0.97)
fig.text(0.03, 0.015, 'Solid: measured container cost. Hatched: from measured step time.\n'
         'H100 \\$3.95/h, A100 \\$2.10/h (Modal). Val on 12.8k windows: 1.337 vs 1.342.',
         fontsize=6.3, color=TXT2, ha='left', va='bottom')
fig.subplots_adjust(left=0.03, right=0.97, top=0.88, bottom=0.2)
fig.savefig('src/speedrun/cost.png', facecolor='white')
