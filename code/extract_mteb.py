"""Rebuild data/mteb_pair_precision_recall.csv from the public MTEB results repository (CC0).
  git clone --depth 1 --filter=blob:none --no-checkout https://github.com/embeddings-benchmark/results mteb
  cd mteb && git sparse-checkout set --no-cone '**/SprintDuplicateQuestions.json' '**/TwitterSemEval2015.json' '**/TwitterURLCorpus.json' && git checkout
  python ../code/extract_mteb.py .   (run inside the clone; writes ../data/mteb_pair_precision_recall.csv)
Data in the shipped CSV: commit 2a9d4f403093148812f1e75b4bbef066f203639e."""
import json,glob,os,csv,collections
rows=[]; skip=collections.Counter()
for f in glob.glob('results/*/*/*.json'):
    task=os.path.basename(f)[:-5]; p=f.split('/')
    try:
        s=json.load(open(f))['scores']; s=s.get('test') or s[list(s)[0]]; s=s[0]
        pr,re,f1=s.get('cosine_precision'),s.get('cosine_recall'),s.get('cosine_f1')
        if pr is None or re is None: skip['no precision/recall']+=1; continue
        rows.append((task,p[1],p[2],pr,re,f1))
    except Exception as e: skip[type(e).__name__]+=1
best={}
for r in sorted(rows,key=lambda r:(r[0],r[1],r[2])): best.setdefault((r[0],r[1]),r)   # first revision per model and task
with open('../data/mteb_pair_precision_recall.csv','w') as o:
    w=csv.writer(o); w.writerow("task model revision precision recall f1".split()); w.writerows(best.values())
print(collections.Counter(k[0] for k in best),"skipped",dict(skip))
