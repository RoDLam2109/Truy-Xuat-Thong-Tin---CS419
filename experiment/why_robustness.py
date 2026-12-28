"""Vì sao độ bền khác nhau: mỗi bộ nhiễu làm mất bao nhiêu term, IDF và điểm BM25 của đáp án.

Chạy sau bước 03 (cần out/02_terms, out/03_index):  uv run python experiment/why_robustness.py
  lost             tỉ lệ term (khác nhau, có trong từ vựng) của câu sạch không còn trong câu lỗi
  idf_lost         như trên, tính theo tổng IDF
  new              tỉ lệ term của câu lỗi không có ở câu sạch
  gold_score_kept  điểm BM25 của đáp án với câu lỗi, chỉ tính term của câu sạch còn lại / với câu sạch
Mỗi số là trung bình theo câu.
"""
import importlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
ix=importlib.import_module('03_index'); m=importlib.import_module('04_models'); ev=importlib.import_module('05_evaluate')
qr=ev.read_qrels(ix.ROOT/'data/zalo_legal/qrels_test.tsv'); best=json.load(open(ix.ROOT/'results/04_tune/best.json'))
ids=json.load(open(ix.DST/'doc_ids.json')); pos={d:i for i,d in enumerate(ids)}
names="no_diacritics telex typo phonetic abbrev mixed_low mixed_medium mixed_high".split()
for k in ix.KINDS:
    v=ix.load_vocab(k); idx=m.load_index(k); W=m.bm25_weights(idx['counts'],**best[k]['bm25']).tocsr()
    C=idx['counts']; df=np.bincount(C.indices,minlength=C.shape[1]); idf=np.log1p((C.shape[0]-df+.5)/(df+.5))
    def load(n): return {i:{v[t] for t in ts if t in v} for i,ts in ix.load_terms(k,n)}
    clean=load('queries_clean.jsonl')
    G={q:np.asarray(W[[pos[d] for d in qr[q]][0]].todense()).ravel() for q in clean}
    print(k,'terms/query',np.mean([len(c) for c in clean.values()]).round(1))
    for n in names:
        noisy=load(f'NoiseV2/test/v2_{n}.jsonl'); L=[];I=[];New=[];Keep=[]
        for q,c in clean.items():
            x=noisy[q]; lost=list(c-x); c_=list(c)
            L.append(len(lost)/len(c)); I.append(idf[lost].sum()/idf[c_].sum())
            New.append(len(x-c)/max(len(x),1))
            s=G[q][c_].sum()
            if s>0: Keep.append(G[q][list(x)].sum()/s)
        print(f'  {n:14s} lost={np.mean(L):.1%} idf_lost={np.mean(I):.1%} new={np.mean(New):.1%} gold_score_kept={np.mean(Keep):.1%}')
