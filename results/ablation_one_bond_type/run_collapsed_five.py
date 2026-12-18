"""Train the 5 collapsed (single edge type) counterparts of the selected full-model members,
then compare full vs collapsed 5-member ensembles on the corrected test group (705).
Usage: python run_collapsed_five.py [--smoke] [--out DIR]
Resumable: members whose checkpoint already exists in OUT are skipped."""
import os, sys, json, time, argparse, logging
import numpy as np, pandas as pd, torch
from sklearn.model_selection import RepeatedKFold
from torch_geometric.loader import DataLoader
ROOT = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'revisiontasks'))
import _pathfix  # noqa
from config import get_config
from model import create_model
from data_module import load_dataset, get_data_splits
from stat_val import train_fold
MEMBERS = [(0, 1), (2, 0), (2, 2), (2, 3), (2, 4)]
META = 'mineral_meta_corrected.csv'

def collapse(g):
    g = g.clone(); g.edge_type = torch.zeros_like(g.edge_type); return g

def predict(models, graphs, collapsed):
    gs = [collapse(g) for g in graphs] if collapsed else graphs
    P, T = [], []
    with torch.no_grad():
        for b in DataLoader(gs, batch_size=32, shuffle=False):
            P.append(np.mean([m(b).numpy() for m in models], axis=0)); T.append(b.y.view(-1, 2).numpy())
    return np.concatenate(P), np.concatenate(T)

def met(p, t):
    e = p - t
    return dict(mae=float(np.abs(e).mean()), rmse=float(np.sqrt((e**2).mean())),
                r2=float(1 - (e**2).sum() / ((t - t.mean())**2).sum()))

def load_models(ckdir, nET, hp, dim, props):
    ms = []
    for r, f in MEMBERS:
        ck = torch.load(os.path.join(ckdir, f'repeat{r}_fold{f}_best.pt'), map_location='cpu', weights_only=False)
        m = create_model(dim, hp['hidden_dim'], hp['num_conv_layers'], nET, 0.0, len(props), props)
        m.load_state_dict(ck['model_state_dict']); m.eval(); ms.append(m)
    return ms

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--smoke', action='store_true', help='1 epoch per member, 2 members, separate output dir')
    ap.add_argument('--out', default=None)
    a = ap.parse_args()
    torch.set_num_threads(4)
    out = a.out or os.path.join(ROOT, 'out_smoke' if a.smoke else 'out_collapsed_five')
    ckdir = os.path.join(out, 'checkpoints'); os.makedirs(ckdir, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s',
                        handlers=[logging.FileHandler(os.path.join(out, 'progress.log')), logging.StreamHandler()])
    log = logging.info
    cfg = get_config(); props = cfg.property_names
    hp = json.load(open(os.path.join(ROOT, 'results', 'best_hyperparameters.json')))
    graphs, meta = load_dataset(os.path.join(cfg.processed_dir, 'mineral_graphs.pt'),
                                os.path.join(cfg.processed_dir, META), props)
    dim = graphs[0].x.shape[1]
    idx = [i for i in meta[meta.group.isin(['training', 'validation'])].index.tolist() if i < len(graphs)]
    tv = [collapse(graphs[i]) for i in idx]
    stats = json.load(open(cfg.property_stats_path))
    w = torch.tensor([stats.get(p, {}).get('normalized_weight', 1.0) for p in props], dtype=torch.float32)
    folds = list(RepeatedKFold(n_splits=5, n_repeats=3, random_state=42).split(tv))
    members = MEMBERS[:2] if a.smoke else MEMBERS
    for r, f in members:
        path = os.path.join(ckdir, f'repeat{r}_fold{f}_best.pt')
        if os.path.exists(path): log(f'skip r{r}f{f} (exists)'); continue
        tri, vai = folds[r * 5 + f]
        trl = DataLoader([tv[i] for i in tri], batch_size=hp['batch_size'], shuffle=True)
        val = DataLoader([tv[i] for i in vai], batch_size=hp['batch_size'], shuffle=False)
        torch.manual_seed(r * 100 + f) if False else None  # seeds left as in the original scripts (unseeded)
        model = create_model(dim, hp['hidden_dim'], hp['num_conv_layers'], 1, hp['dropout'], len(props), props)
        t0 = time.time(); log(f'START collapsed r{r}f{f} train={len(tri)} val={len(vai)}')
        md, st = train_fold(model, trl, val, torch.device('cpu'), hp['learning_rate'], hp['weight_decay'], cfg,
                            max_epochs=1 if a.smoke else 200, property_weights=w)
        torch.save({'model_state_dict': st, 'val_mae': md[cfg.primary_property], 'val_mae_dict': md, 'repeat': r,
                    'fold': f, 'hyperparameters': hp, 'property_names': props, 'num_edge_types': 1,
                    'ablation_mode': 'collapsed'}, path)
        log(f'DONE r{r}f{f} val_mae={md} time={time.time()-t0:.0f}s')
    if a.smoke:
        log('smoke test finished (training path OK); running eval path on available members'); 
    _, _, test = get_data_splits(graphs, meta); log(f'test n={len(test)}')
    mem_save = MEMBERS
    if a.smoke:
        globals()['MEMBERS'] = members
    full = load_models(os.path.join(ROOT, 'results', 'cv_results', 'checkpoints'), 4, hp, dim, props)
    col = load_models(ckdir, 1, hp, dim, props)
    pf, tf = predict(full, test, False); pc, tc = predict(col, test, True)
    assert np.allclose(np.nan_to_num(tf), np.nan_to_num(tc))
    rng = np.random.default_rng(0); n = len(tf); res = {}
    boots = rng.integers(0, n, size=(2000, n))
    for j, p in enumerate(props):
        ok = ~np.isnan(tf[:, j]); t = tf[ok, j]; ef = np.abs(pf[ok, j] - t); ec = np.abs(pc[ok, j] - t)
        d = ec - ef; bi = rng.integers(0, len(t), size=(2000, len(t)))
        bd = d[bi].mean(1)
        res[p] = dict(n=int(ok.sum()), full=met(pf[ok, j], t), collapsed=met(pc[ok, j], t),
                      mae_diff_collapsed_minus_full=float(d.mean()),
                      ci95=[float(np.percentile(bd, 2.5)), float(np.percentile(bd, 97.5))])
        log(f'{p}: {json.dumps(res[p])}')
    json.dump(res, open(os.path.join(out, 'ablation_corrected_results.json'), 'w'), indent=2)
    pd.DataFrame({'full_fe': pf[:, 0], 'col_fe': pc[:, 0], 'true_fe': tf[:, 0], 'full_bg': pf[:, 1],
                  'col_bg': pc[:, 1], 'true_bg': tf[:, 1]}).to_csv(os.path.join(out, 'test_predictions_both.csv'), index=False)
    log('ALL DONE')

if __name__ == '__main__':
    main()
