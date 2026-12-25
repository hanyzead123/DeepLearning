import argparse
from pathlib import Path
import pandas as pd
from scipy.stats import t
p=argparse.ArgumentParser(); p.add_argument('metrics'); p.add_argument('output'); a=p.parse_args()
out=Path(a.output); out.mkdir(parents=True,exist_ok=True)
f=pd.read_csv(a.metrics)
ids={'dense':'a_dense_r1','ef':'a_topk_ef_r0.01','cb_dense':'c_cb_dense_r1','cb_ef':'c_cb_topk_ef_r0.01'}
metrics=['balanced_accuracy','head_accuracy','tail_accuracy','worst_class_accuracy','macro_f1']
means=[]; contrasts=[]; seeds=[]
for endpoint in ['best_val','final_val']:
 d={k:f[(f.configuration=='cifar10_ir100_resnet20_s4_'+v)&(f.endpoint==endpoint)].set_index('seed')[metrics]*100 for k,v in ids.items()}
 for k,x in d.items():
  assert len(x)==5 and x.index.is_unique and set(x.index)=={314159,271828,161803,141421,173205} and x.notna().all().all()
  ref=d['cb_dense' if k.startswith('cb_') else 'dense']; x['cd']=ref.tail_accuracy-x.tail_accuracy-ref.head_accuracy+x.head_accuracy
  means.append(dict(endpoint=endpoint,method=k,**x.mean().to_dict()))
  for seed,row in x.iterrows(): seeds.append(dict(endpoint=endpoint,method=k,seed=seed,**row.to_dict()))
 for label,x in [('cb_dense_minus_dense',d['cb_dense']-d['dense']),('cb_ef_minus_ef',d['cb_ef']-d['ef']),('cb_ef_minus_cb_dense',d['cb_ef']-d['cb_dense']),('ef_minus_dense',d['ef']-d['dense']),('compression_effect_interaction',(d['cb_ef']-d['cb_dense'])-(d['ef']-d['dense']))]:
  for m in x.columns:
   v=x[m]; sd=v.std(); h=t.ppf(.975,4)*sd/5**.5
   contrasts.append(dict(endpoint=endpoint,contrast=label,metric=m,n=5,mean=v.mean(),sd=sd,ci_low=v.mean()-h,ci_high=v.mean()+h))
for name,rows in [('class_balanced_means',means),('class_balanced_contrasts',contrasts),('class_balanced_seed_metrics',seeds)]: pd.DataFrame(rows).to_csv(out/(name+'.csv'),index=False)
print(pd.DataFrame(means).to_string(index=False)); print(pd.DataFrame(contrasts).query("metric in ['tail_accuracy','cd']").to_string(index=False))
