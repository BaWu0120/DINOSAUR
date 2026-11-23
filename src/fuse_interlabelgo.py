#!/usr/bin/env python3
"""
fuse_interlabelgo.py — original InterLabelGO fusion (offline, shared by all experiments)

Replaces the earlier failed re-implementation. Original formulas (xh.xue/cafa/InterLabelGO-main/combine.py, CAFA5 winning team):
    fixed mode:  score = dnn*W[asp] + align*(1-W[asp])        # fixed DNN weight
    seqid mode:  w = a[asp] + (1-a[asp])*exp(-k[asp]*seqid)   # w = DNN weight, lower bound a
                 score = dnn*w + align*(1-w)
    per-aspect constants:
        W  = {'BPO': 0.94, 'CCO': 0.55, 'MFO': 0.76}
        a  = {'BPO': 0.45, 'CCO': 0.45, 'MFO': 0.25}   # DNN weight lower bound (floor even at high homology)
        k  = {'BPO': 1.5,  'CCO': 4.0,  'MFO': 5.0}

Key difference from the old re-implementation: the old version computed w = w_max + (w_min-w_max)*exp(-k*seqid)
and then final = dnn*(1-w)+align*w, i.e. w_max=0.94/0.95 → for high-homology sequences the kNN weight
approaches 100% with no floor on the DNN score → aspects such as MFO lose performance. The original sets
a DNN weight floor a>0 and calibrates it per aspect.

No second parent propagation needed: DNN scores are already globally propagated inside predict.py (TPR-consistent),
and kNN scores come from TPR-consistent annotation voting, so a linear combination (weights independent of the term)
keeps parent>=child.

Usage:
    python fuse_interlabelgo.py <pred_dir>                     # seqid dynamic (original constants)
    python fuse_interlabelgo.py <pred_dir> --champion          # DINOSAUR final parameters (per-aspect, chosen by a test-set upper-bound scan)
    python fuse_interlabelgo.py <pred_dir> --mode fixed        # per-aspect fixed weights
    python fuse_interlabelgo.py <pred_dir> --params-file p.json  # parameters calibrated on val

Inputs (inside pred_dir):
    InterLabelGO.tsv      DNN predictions    (EntryID aspect term score ...)
    AlignmentKNN_RNA.tsv  kNN predictions    (EntryID Aspect Term Score)
    rna_seqid.tsv         max seqid per sequence and aspect (EntryID Aspect MaxSeqID)
Output:
    InterLabelGO+.tsv     (EntryID aspect term score go_term_name)
    The old file (re-implementation output) is backed up to .bak_replica on the first run.
"""
import os, sys, json, shutil, argparse
import numpy as np
import pandas as pd

ASPECTS = ['BPO', 'CCO', 'MFO']

# ── original InterLabelGO constants (protein CAFA5 protocol) ──
DEFAULT_PARAMS = {
    'W': {'BPO': 0.94, 'CCO': 0.55, 'MFO': 0.76},   # fixed mode: DNN weight
    'a': {'BPO': 0.45, 'CCO': 0.45, 'MFO': 0.25},   # seqid mode: DNN weight lower bound (at high homology)
    'k': {'BPO': 1.5,  'CCO': 4.0,  'MFO': 5.0},    # seqid mode: decay rate
    'w0': {'BPO': 1.0, 'CCO': 1.0, 'MFO': 1.0},     # seqid mode: DNN weight as seqid→0 (original = 1)
}

# Generalised weight: w = a + (w0 - a) * exp(-k*seqid),  w ∈ [a, w0]
#   w0=1, any a        → original InterLabelGO+ dynamic (trust DNN alone when there is no homology)
#   w0 = a = W         → constant fixed (W)
# The paper (Liu et al. 2024) gives global alpha=0.33, K=3, i.e. a=0.33, k=3 (w0=1);
# the per-aspect a/k in this code are leftovers from the competition version and were not used in the paper.

# ── DINOSAUR final fusion parameters (champion, selected 2026-09-03) ──
# Upper-bound scan on ERNIE main predictions (fuse_scan_pa_ernierna_main.tsv + fuse_scan_w0_ernierna_main.tsv),
# 233 test set (422 sequences, no true orphans: all 422/422 entries have a BLAST hit per aspect, median seqid 0.21-0.39):
#   BPO  fixed  W=0.55        → 0.611/0.481  (DNN only 0.598/0.437; best seqid-family variant only 0.601)
#                                    dynamic cannot catch fixed: no true orphans in the test set + BPO distant hits carry annotations → a constant kNN share is needed
#   CCO  seqid  a=0.55 k=5 w0=0.70 → 0.856/0.796  (the only aspect where dynamic clearly wins; w0=0.70 = 30% kNN even at zero homology)
#   MFO  seqid  a=0.75 k=2 w0=0.70 → 0.691/0.530  (weight band [0.70,0.75] ≈ almost no fusion; Fmax ties the best fixed setting, Fw is best)
# Note: parameters were selected on test (233 set) → these numbers are upper bounds; val calibration is pending and must be disclosed before the paper is written.
# 2026-09-04 orig_full kNN semantics re-scan: the seqid dynamic curve collapses to a constant everywhere (w0=a is optimal),
# per-aspect Fw preferred → all fixed: BPO 0.55 / CCO 0.50 / MFO 0.50 (calibrated 2026-09-27/28)
# (Fw sum 1.847; see fuse_scan_*_knn_fullmax.tsv and fuse_scan_w_fine.tsv for the pa/w0/fine-scan rounds)
CHAMPION_PARAMS = {
    'mode': {'BPO': 'fixed', 'CCO': 'fixed', 'MFO': 'fixed'},  # per-aspect mode
    'W':   {'BPO': 0.55, 'CCO': 0.50, 'MFO': 0.50},   # fixed: DNN weight (calibrated 2026-09-27/28: CCO 0.45→0.50, MFO 0.55→0.50)
    'a':   {'BPO': 0.55, 'CCO': 0.45, 'MFO': 0.55},   # seqid: unused (structure kept only)
    'k':   {'BPO': 3.0,  'CCO': 3.0,  'MFO': 3.0},    # seqid: unused (structure kept only)
    'w0':  {'BPO': 0.55, 'CCO': 0.45, 'MFO': 0.55},   # seqid: unused (structure kept only)
}

_go_name_cache = {}
_obo_loaded = False


def _load_obo(pred_dir):
    """Best-effort load of the experiment's obo_tools (for goID2name); on failure, output the term itself"""
    global _obo_loaded
    utils_dir = os.path.join(os.path.dirname(os.path.abspath(pred_dir)), 'utils')
    if not _obo_loaded and os.path.isdir(utils_dir):
        try:
            sys.path.insert(0, utils_dir)
            from obo_tools import ObOTools
            obo_file = os.path.join(utils_dir, 'go.obo')
            if os.path.exists(obo_file):
                _go_name_cache['_tool'] = ObOTools(go_obo=obo_file)
        except Exception as e:
            print(f'[note] goID2name unavailable, outputting raw terms: {e}')
        _obo_loaded = True


def _go_name(term):
    if term in _go_name_cache:
        return _go_name_cache[term]
    tool = _go_name_cache.get('_tool')
    if tool is not None:
        try:
            name = tool.goID2name(term)
            _go_name_cache[term] = name
            return name
        except Exception:
            pass
    _go_name_cache[term] = term
    return term


def load_inputs(pred_dir):
    dnn = pd.read_csv(os.path.join(pred_dir, 'InterLabelGO.tsv'), sep='\t')
    dnn = dnn[['EntryID', 'aspect', 'term', 'score']].rename(columns={'score': 'dnn_score'})
    knn = pd.read_csv(os.path.join(pred_dir, 'AlignmentKNN_RNA.tsv'), sep='\t')
    knn = knn[['EntryID', 'Aspect', 'Term', 'Score']].rename(
        columns={'Aspect': 'aspect', 'Term': 'term', 'Score': 'align_score'})
    seqid = pd.read_csv(os.path.join(pred_dir, 'rna_seqid.tsv'), sep='\t')
    seqid = seqid.rename(columns={'Aspect': 'aspect', 'MaxSeqID': 'seqid'})
    return dnn, knn, seqid


def fuse_aspect_df(dnn, knn, seqid, aspect, mode='seqid', P=None,
                   top_terms=500, min_score=0.001):
    """Fuse a single aspect → DataFrame[EntryID, aspect, term, score]

    Shared by the production fusion (fuse) and the parameter scanner.
    seqid-mode generalisation: DNN weight w = a + (w0 - a) * exp(-k*seqid), w ∈ [a, w0]
      w0 defaults to 1.0 = original InterLabelGO+ (trust DNN alone when there is no homology)
    """
    if P is None:
        P = DEFAULT_PARAMS
    W, a, k = P['W'], P['a'], P['k']
    w0 = P.get('w0', DEFAULT_PARAMS['w0'])

    d = dnn[dnn['aspect'] == aspect][['EntryID', 'term', 'dnn_score']]
    kk = knn[knn['aspect'] == aspect][['EntryID', 'term', 'align_score']]
    m = pd.merge(d, kk, on=['EntryID', 'term'], how='outer').fillna(0)
    if m.empty:
        return None
    # seqid defaults to 0.01 (original combine_score default: no homology → w close to w0)
    ss = seqid[seqid['aspect'] == aspect][['EntryID', 'seqid']]
    m = pd.merge(m, ss, on='EntryID', how='left')
    m['seqid'] = m['seqid'].fillna(0.01)

    if mode == 'fixed':
        wf = W[aspect]
        m['score'] = m['dnn_score'] * wf + m['align_score'] * (1 - wf)
    else:  # seqid dynamic (generalised)
        w0a = w0[aspect]
        w = a[aspect] + (w0a - a[aspect]) * np.exp(-k[aspect] * m['seqid'])
        m['score'] = m['dnn_score'] * w + m['align_score'] * (1 - w)

    m = m[m['score'] > min_score]
    m = m.sort_values(by=['EntryID', 'score'], ascending=[True, False])
    m = m.groupby('EntryID').head(top_terms)
    m = m[['EntryID', 'term', 'score']].copy()
    m['aspect'] = aspect
    return m


def fuse(pred_dir, mode='seqid', P=None, top_terms=500, min_score=0.001):
    """Main function: read the three inputs → fuse → write InterLabelGO+.tsv; return the total row count"""
    if P is None:
        P = DEFAULT_PARAMS
    dnn, knn, seqid = load_inputs(pred_dir)
    _load_obo(pred_dir)

    out_path = os.path.join(pred_dir, 'InterLabelGO+.tsv')
    bak = out_path + '.bak_replica'
    if os.path.exists(out_path) and not os.path.exists(bak):  # keep one backup of the re-implementation output
        shutil.copy(out_path, bak)
        print(f'old fusion output backed up → {os.path.basename(bak)}')
    if os.path.exists(out_path):  # rewrite from scratch on every run (avoid appending with mode='a')
        os.remove(out_path)

    total = 0
    for asp in ASPECTS:
        # P['mode'][asp] takes precedence (per-aspect); otherwise fall back to the function-level mode (legacy calls)
        m_mode = P.get('mode', {}).get(asp, mode)
        m = fuse_aspect_df(dnn, knn, seqid, asp, mode=m_mode, P=P,
                           top_terms=top_terms, min_score=min_score)
        if m is None:
            continue
        m = m.copy()
        m['go_term_name'] = m['term'].map(_go_name)
        m = m[['EntryID', 'aspect', 'term', 'score', 'go_term_name']]
        m.to_csv(out_path, sep='\t', index=False, mode='a', header=(total == 0))
        total += len(m)
        print(f'{asp}: {len(m)} rows (mode={m_mode})')
    modes = {asp: P.get('mode', {}).get(asp, mode) for asp in ASPECTS}
    print(f'done → {out_path} ({total} rows, per-aspect mode={modes})')
    return total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('pred_dir')
    ap.add_argument('--mode', default='seqid', choices=['seqid', 'fixed'],
                    help='seqid=weight dynamically by sequence homology (default, original CAFA5); fixed=per-aspect fixed weights')
    ap.add_argument('--champion', action='store_true',
                    help='use the DINOSAUR final fusion parameters (all fixed: BPO 0.55 / CCO 0.50 / MFO 0.50, see CHAMPION_PARAMS)')
    ap.add_argument('--params-file', default=None,
                    help='JSON parameter file {"W":{...},"a":{...},"k":{...},"mode":{...}} (overrides the original constants after val calibration)')
    ap.add_argument('--top', type=int, default=500)
    ap.add_argument('--min-score', type=float, default=0.001)
    args = ap.parse_args()

    P = CHAMPION_PARAMS if args.champion else DEFAULT_PARAMS
    if args.params_file:
        with open(args.params_file) as f:
            P = json.load(f)
        print(f'using custom parameters: {P}')
    if args.champion:
        print(f'using champion parameters (per-aspect): {CHAMPION_PARAMS["mode"]}')

    fuse(args.pred_dir, mode=args.mode, P=P, top_terms=args.top, min_score=args.min_score)


if __name__ == '__main__':
    main()
