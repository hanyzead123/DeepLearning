import csv, json, zipfile, re, hashlib, sys, itertools
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scipy import stats
z=zipfile.ZipFile(sys.argv[1]); out=Path(sys.argv[2]); out.mkdir(parents=True,exist_ok=True)
b='results/stage4/local4060_confirm_v1/'
def j(n): return json.loads(z.read(n))
def c(n): return list(csv.DictReader(z.read(n).decode('utf-8-sig').splitlines()))
assert z.testzip() is None
manifest=j('WINDOWS_RAW_EVIDENCE_SHA256.json'); print('manifest structure',str(manifest)[:400])
a=j(b+'assignment.json'); runs=a['runs']; seeds={314159,271828,161803,141421,173205}; groups=defaultdict(set); records=[]; issues=[]
assert len(runs)==145 and len({r['run_id'] for r in runs})==145
assert {n.split('/')[4] for n in z.namelist() if n.startswith(b+'runs/')}=={r['run_id'] for r in runs}
for r in runs:
 rid=r['run_id']; p=b+'runs/'+rid+'/'; m=j(p+'metadata.json'); f=j(p+'final_metrics.json'); e=c(p+'epoch_metrics.csv'); s=j(p+'status.json'); cfg=r['config']; seed=cfg['training']['seed']; key=rid.rsplit('_s',1)[0]; groups[key].add(seed)
 def check(ok,label):
  if not ok: issues.append((rid,label))
 check(s['status']=='completed' and s['run_id']==rid,'status'); check(m==f['metadata'] and m['run_id']==rid and m['seed']==seed and m['config_hash']==r['config_hash'] and m['source_sha256']==r['source_sha256'],'identity'); check(m['validation_only'] and not m['is_smoke_test'] and not m['matmul_allow_tf32'] and not m['cudnn_allow_tf32'],'scope'); check([int(x['epoch']) for x in e]==list(range(1,101)),'epochs')
 best=max(e,key=lambda x:float(x['val_balanced_accuracy'])); check(int(best['epoch'])==f['best_val']['epoch'],'best epoch')
 for label, suffix, row in [('best_val','_best',best),('final_val','',e[-1])]:
  v=f[label] if label=='best_val' else f['validation']; pc=c(p+'validation'+suffix+'_per_class_metrics.csv'); cm=c(p+'validation'+suffix+'_confusion_matrix.csv'); n=100 if m['dataset']=='cifar100' else 10; mat=np.array([[int(x[f'pred_{i}']) for i in range(n)] for x in cm]); rec=mat.diagonal()/mat.sum(axis=1); g=np.array([x['group'] for x in pc]); check(len(pc)==n and list(map(int,[x['class_id'] for x in pc]))==list(range(n)) and [int(x['true_class']) for x in cm]==list(range(n)),label+' class ids'); check(np.all(mat>=0) and np.all(mat.sum(axis=1)==5000//n) and np.allclose(rec,[float(x['recall']) for x in pc]),label+' confusion recall'); check('confusion_matrix' not in v or np.allclose(mat,v['confusion_matrix']),label+' JSON confusion'); check(Counter(g)=={'head':3*n//10,'medium':4*n//10,'tail':3*n//10},label+' group sizes');
  for metric,val in [('balanced_accuracy',rec.mean()),('overall_accuracy',mat.trace()/mat.sum()),('head_accuracy',rec[g=='head'].mean()),('medium_accuracy',rec[g=='medium'].mean()),('tail_accuracy',rec[g=='tail'].mean()),('worst_class_accuracy',rec.min())]:
   check(np.isclose(v[metric],val,atol=1e-12,rtol=0),label+' '+metric+' confusion'); check(np.isclose(v[metric],float(row['val_'+metric]),atol=1e-12,rtol=0),label+' '+metric+' epoch')
  records.append(dict(run_id=rid,configuration=key,seed=seed,tier=r['tier'],endpoint=label,epoch=int(row['epoch']),**{k:v[k] for k in ['overall_accuracy','balanced_accuracy','head_accuracy','medium_accuracy','tail_accuracy','macro_f1','worst_class_accuracy']}))
assert len(groups)==29 and all(x==seeds for x in groups.values()); print('issues',len(issues),issues[:30]); print('tiers',Counter(r['tier'] for r in runs));
with (out/'verified_metrics.csv').open('w',newline='') as f: w=csv.DictWriter(f,fieldnames=records[0]);w.writeheader();w.writerows(records)
(out/'verification.json').write_text(json.dumps(dict(runs=len(runs),epochs=len(runs)*100,configurations=len(groups),issues=issues),indent=2))
if issues: sys.exit(1)
res=[]
for endpoint in ['best_val','final_val']:
 d={(r['configuration'],r['seed']):r for r in records if r['endpoint']==endpoint}
 def cd(prefix,method,seed):
  dense=d[prefix+'dense_r1',seed]; sparse=d[prefix+method+'_r0.01',seed]; return 100*((dense['tail_accuracy']-sparse['tail_accuracy'])-(dense['head_accuracy']-sparse['head_accuracy']))
 p='cifar10_ir100_resnet20_s4_a_'; q='cifar10_ir1_n11165_resnet20_s4_a_bal_'; x=np.array([cd(p,'topk',s) for s in sorted(seeds)]); y=np.array([cd(q,'topk',s) for s in sorted(seeds)]); ef=np.array([cd(p,'topk_ef',s) for s in sorted(seeds)]); family=[]
 for h,v in [('H1',x),('H2',x-y),('H3',x-ef)]:
  mean=v.mean(); sd=v.std(ddof=1); se=sd/np.sqrt(5); pv=float(stats.ttest_1samp(v,0).pvalue) if sd else None; flip=np.mean([abs(np.mean(v*np.array(sign)))>=abs(mean)-1e-12 for sign in itertools.product([-1,1],repeat=5)]); family.append(dict(endpoint=endpoint,hypothesis=h,seed_values=v.tolist(),mean_pp=mean,sd_pp=sd,ci95=[mean-stats.t.ppf(.975,4)*se,mean+stats.t.ppf(.975,4)*se],ci_simultaneous=[mean-stats.t.ppf(1-.05/6,4)*se,mean+stats.t.ppf(1-.05/6,4)*se],p=pv,dz=mean/sd if sd else None,sign_flip=float(flip)))
 prev=0
 for i,r in enumerate(sorted(family,key=lambda r:r['p'] if r['p'] is not None else 1)):
  prev=max(prev,min(1,(3-i)*(r['p'] if r['p'] is not None else 1)));r['holm_p']=prev
 res+=family
(out/'primary_validation_contrasts.json').write_text(json.dumps(res,indent=2));print(json.dumps(res,indent=2))
