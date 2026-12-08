import glob, os, pandas as pd
def read(f, n):
    rows = []
    for ln in open(f).read().splitlines()[1:]:
        p = ln.split(',', n - 1)
        if len(p) >= 3 and p[2].strip().lstrip('-').isdigit():
            rows.append(p[:4] + [''] * (4 - len(p[:4])))
    return pd.DataFrame(rows, columns=['block', 'cell', 'label', 'x'])
M = pd.concat([read(f, 4) for f in glob.glob('work/cell_marks_*.csv')])
L = pd.concat([read(f, 5) for f in glob.glob('work/cell_labels_*.csv')]); L['label'] = L.label.astype(int); L = L[L.label > 0]
nb = L.x.fillna('').map(lambda s: len([x for x in s.split(';') if x.strip()]))
print('tiles rendered', len(glob.glob('work/overview/*.png')), '| marks', len(M), 'on', M.block.nunique(), 'tiles')
print('confirmed cells', len(L), '| good points', int((25 - nb).sum()), f'≈ {(25 - nb).sum() * 58212 / 1e9:.2f} GB')
print(L.label.value_counts().sort_index().to_dict())
