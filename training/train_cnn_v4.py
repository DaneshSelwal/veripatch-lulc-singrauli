# %% [markdown]
# # Singrauli LULC v4 – patch CNN trained on eye-confirmed cells + gold sites, block-grouped spatial CV
# * Cells: 500 m cells marked zoomed-out and confirmed zoomed-in by eye (CELL_PROTOCOL.md); one 21×21×33 window per
#   good sample point (≤25 per cell). Gold: 807 visually labelled 50 m sites (9 patches each, as in v2/v3).
# * Folds: 5-fold StratifiedGroupKFold over **5 km blocks** (cells and gold sites of a block always together).
#   Validation for early stopping = 15% of training blocks. Scaler fitted on training data only.
# * Reported: (a) gold-site OA/F1 (comparable to v2 0.77 / v3 0.80), (b) cell-level OA/F1 (majority of a cell's points),
#   (c) point-level OA. No model output was used to create any label.

# %%
import glob, json, numpy as np, pandas as pd, tensorflow as tf
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import classification_report, confusion_matrix, f1_score, accuracy_score
tf.keras.utils.set_random_seed(42)
print(tf.__version__, tf.config.list_physical_devices('GPU'))

P, EPOCHS, BATCH = 15, 40, 128
NAMES = {1: 'Water', 2: 'Dense forest', 3: 'Open forest/Scrub', 4: 'Cropland', 5: 'Fallow/Barren', 6: 'Settlement',
         7: 'Industrial', 8: 'Active mining', 9: 'Overburden dump', 10: 'Fly-ash pond'}
f = lambda n: glob.glob(f'/kaggle/input/**/{n}', recursive=True)[0]

# gold sites: 9 patches each (core 3x3 centres)
d = np.load(f('site_windows.npz'), allow_pickle=True)
OFFS = [(dr, dc) for dr in (-1, 0, 1) for dc in (-1, 0, 1)]
h = P // 2
Xd = d['X'].astype(np.float32)                                       # decompress once
Xg = np.stack([Xd[i, 10 + dr - h:10 + dr + h + 1, 10 + dc - h:10 + dc + h + 1]
               for i in range(len(Xd)) for dr, dc in OFFS]); del Xd
yg_raw = np.repeat(d['label'].astype(int), 9); bg = np.repeat(d['block_id'].astype(int), 9)
gid = np.repeat(np.arange(len(d['label'])), 9)                       # gold site id

# cells: one centred patch per point
Xc = np.load(f('cells_v4.npy'), mmap_mode='r')[:, 10 - h:10 + h + 1, 10 - h:10 + h + 1].astype(np.float32)
mc = pd.read_csv(f('cells_v4_meta.csv'))
yc_raw = mc.label.values.astype(int); bc = mc.block_id.values.astype(int)
cid = pd.factorize(mc.block_id.astype(str) + '_' + mc.cell)[0]      # cell id

X = np.concatenate([Xg, Xc]); del Xg, Xc
X[~np.isfinite(X)] = np.nan
y_raw = np.concatenate([yg_raw, yc_raw]); blocks = np.concatenate([bg, bc])
is_gold = np.r_[np.ones(len(yg_raw), bool), np.zeros(len(yc_raw), bool)]
unit = np.r_[gid, cid + gid.max() + 1]                                # site/cell id for aggregation
classes = sorted(np.unique(y_raw)); names = [NAMES[c] for c in classes]
y = np.searchsorted(classes, y_raw)
print(X.shape, '| gold patches', is_gold.sum(), '| cell points', (~is_gold).sum(), '| blocks', len(np.unique(blocks)))
print(pd.crosstab(pd.Series(y_raw).map(NAMES), np.where(is_gold, 'gold', 'cell')))


def scaler(Xp):
    flat = Xp.reshape(-1, Xp.shape[-1])
    return np.nanmean(flat, 0), np.nanstd(flat, 0) + 1e-6


def scale(Xp, mu, sd):
    return np.nan_to_num((Xp - mu) / sd, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def augment(x, lab, w):
    x = tf.image.rot90(x, tf.random.uniform([], 0, 4, tf.int32))
    x = tf.cond(tf.random.uniform([]) < 0.5, lambda: tf.image.flip_left_right(x), lambda: x)
    return x, lab, w


def build(nb, nc):
    L = tf.keras.layers
    m = tf.keras.Sequential([
        L.Input((P, P, nb)), L.Conv2D(64, 1, activation='relu'),
        L.Conv2D(64, 3, padding='same', activation='relu'), L.BatchNormalization(),
        L.Conv2D(96, 3, padding='same', activation='relu'), L.BatchNormalization(), L.MaxPooling2D(2),
        L.Conv2D(128, 3, padding='same', activation='relu'), L.BatchNormalization(),
        L.GlobalAveragePooling2D(), L.Dropout(0.4), L.Dense(128, activation='relu'), L.Dropout(0.4),
        L.Dense(nc, activation='softmax')])
    m.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    return m


# %%
# stratify block folds by each block's dominant class
blk = pd.DataFrame({'b': blocks, 'y': y}).groupby('b').y.agg(lambda s: s.value_counts().idxmax())
sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
bfolds = [blk.index.values[te] for _, te in sgkf.split(np.zeros(len(blk)), blk.values, blk.index.values)]
prob = np.zeros((len(y), len(classes)), np.float32); rows = []
for k, tb in enumerate(bfolds):
    te = np.where(np.isin(blocks, tb))[0]
    trb = np.setdiff1d(blk.index.values, tb); rng = np.random.default_rng(k)
    vb = rng.choice(trb, max(1, int(0.15 * len(trb))), replace=False)
    va = np.where(np.isin(blocks, vb))[0]; tr = np.where(~np.isin(blocks, np.r_[tb, vb]))[0]
    mu, sd = scaler(X[tr][::4])
    Xtr, Xva, Xte = scale(X[tr], mu, sd), scale(X[va], mu, sd), scale(X[te], mu, sd)
    # class-balanced sample weights
    cw = len(tr) / (len(classes) * np.maximum(np.bincount(y[tr], minlength=len(classes)), 1))
    ds = (tf.data.Dataset.from_tensor_slices((Xtr, y[tr], cw[y[tr]].astype(np.float32))).shuffle(len(tr), seed=k)
          .map(augment, num_parallel_calls=tf.data.AUTOTUNE).batch(BATCH).prefetch(2))
    m = build(X.shape[-1], len(classes))
    m.fit(ds, validation_data=(Xva, y[va]), epochs=EPOCHS, verbose=2,
          callbacks=[tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=8, restore_best_weights=True),
                     tf.keras.callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.3, patience=3, min_lr=1e-5)])
    prob[te] = m.predict(Xte, verbose=0, batch_size=512)
    g, c = te[is_gold[te]], te[~is_gold[te]]
    rows.append(dict(fold=k, n_test_blocks=len(tb), gold_patchOA=accuracy_score(y[g], prob[g].argmax(1)) if len(g) else np.nan,
                     cell_pointOA=accuracy_score(y[c], prob[c].argmax(1)) if len(c) else np.nan))
    print(rows[-1], flush=True)
    del Xtr, Xva, Xte, ds, m; tf.keras.backend.clear_session()


# %%
def unit_eval(mask, tag):
    df = pd.DataFrame(prob[mask]); df['u'] = unit[mask]; df['y'] = y[mask]
    agg = df.groupby('u').mean(numeric_only=True)
    yt, yp = agg.y.round().astype(int).values, agg.drop(columns='y').values.argmax(1)
    lab = sorted(set(yt) | set(yp))
    print(f'\n=== {tag}: {len(agg)} units | OA {accuracy_score(yt, yp):.3f} | macroF1 {f1_score(yt, yp, average="macro"):.3f}')
    print(classification_report(yt, yp, labels=lab, target_names=[names[i] for i in lab], digits=3, zero_division=0))
    print(pd.DataFrame(confusion_matrix(yt, yp, labels=lab), index=[names[i] for i in lab], columns=[names[i] for i in lab]))
    return dict(OA=accuracy_score(yt, yp), macroF1=f1_score(yt, yp, average='macro'),
                report=classification_report(yt, yp, labels=lab, target_names=[names[i] for i in lab], output_dict=True,
                                             zero_division=0),
                confusion=confusion_matrix(yt, yp, labels=lab).tolist())


res = dict(folds=rows, gold_sites=unit_eval(is_gold, 'GOLD SITES (comparable to v2/v3)'),
           cells=unit_eval(~is_gold, 'CELLS (majority of points)'),
           cell_pointOA=accuracy_score(y[~is_gold], prob[~is_gold].argmax(1)), classes=names)
print('cell point OA', round(res['cell_pointOA'], 3))
np.save('oof_prob_v4.npy', prob)
json.dump(res, open('cv_results_v4.json', 'w'), indent=1, default=float)
print('saved')
