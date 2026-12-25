import argparse, zipfile, re
from pathlib import Path
import pandas as pd
from scipy.stats import t
p=argparse.ArgumentParser(); p.add_argument('archive'); p.add_argument('output'); a=p.parse_args(); out=Path(a.output); out.mkdir(parents=True,exist_ok=True)
rows=[]
with zipfile.ZipFile(a.archive) as z:
 for name in z.namelist():
  m=re.fullmatch(r'results/stage4/local4060_confirm_v1/runs/cifar10_ir100_resnet20_s4_([ab])_(.+)_r([\d.]+)_s(\d+)/gradient_metrics.csv',name)
  if not m: continue
  tier,method,ratio,seed=m.groups(); d=pd.read_csv(z.open(name)); assert list(d.epoch)==[1,*range(10,101,10)],name
  cols=['head_energy_retention','tail_energy_retention','tail_minus_head_energy_retention','head_direction_cosine','tail_direction_cosine','relative_error_mean','residual_l2_mean']
  assert d[cols].notna().all().all(),name
  rows.append(dict(method=method,seed=int(seed),**d[cols].mean().to_dict()))
f=pd.DataFrame(rows); assert len(f)==35 and f.groupby('method').seed.nunique().eq(5).all(); f.to_csv(out/'mechanism_seed_means.csv',index=False)
g=f.groupby('method').mean(numeric_only=True).drop(columns='seed'); g.to_csv(out/'mechanism_method_means.csv'); print(g.to_string())
res=[]
for method,base in [('topk','dense'),('topk_ef','topk'),('msgc_score','topk_ef'),('msgc_score','msgc_shuffle')]:
 if method not in g.index or base not in g.index: continue
 for col in cols:
  x=f[f.method==method].set_index('seed')[col]-f[f.method==base].set_index('seed')[col]; assert len(x)==5 and x.notna().all(); mean=x.mean(); half=t.ppf(.975,4)*x.std()/5**.5; res.append(dict(method=method,baseline=base,metric=col,mean=mean,ci_low=mean-half,ci_high=mean+half))
pd.DataFrame(res).to_csv(out/'mechanism_paired_contrasts.csv',index=False); print(pd.DataFrame(res).to_string(index=False))
