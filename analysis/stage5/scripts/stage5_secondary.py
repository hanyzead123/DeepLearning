import argparse
from pathlib import Path
import pandas as pd
import numpy as np
from scipy.stats import t

def main():
    p=argparse.ArgumentParser(); p.add_argument('metrics',type=Path); p.add_argument('output',type=Path); a=p.parse_args()
    d=pd.read_csv(a.metrics); prefix='cifar10_ir100_resnet20_s4_'
    methods={'Dense':'a_dense_r1','Top-K':'a_topk_r0.01','EF':'a_topk_ef_r0.01','MSGC':'b_msgc_score_r0.01','Shuffle':'b_msgc_shuffle_r0.01','Periodic5':'b_msgc_periodic5_r0.01','Random-K':'b_randomk_unscaled_r0.01'}
    seeds={314159,271828,161803,141421,173205}; rows=[]; means=[]
    for endpoint in ['best_val','final_val']:
        x={}
        for name,suffix in methods.items():
            v=d[(d.configuration==prefix+suffix)&(d.endpoint==endpoint)].set_index('seed').sort_index()
            if len(v)!=5 or set(v.index)!=seeds: raise ValueError((name,endpoint,'invalid seeds'))
            x[name]=v[['balanced_accuracy','head_accuracy','medium_accuracy','tail_accuracy','macro_f1','worst_class_accuracy']]*100
            if not np.isfinite(x[name].to_numpy()).all(): raise ValueError('nonfinite metrics')
        for name,v in x.items():
            v['CD']=x['Dense'].tail_accuracy-v.tail_accuracy-x['Dense'].head_accuracy+v.head_accuracy
            means.append(dict(endpoint=endpoint,method=name,**v.mean().to_dict()))
        for ref in methods:
            if ref=='MSGC': continue
            for metric in ['tail_accuracy','balanced_accuracy','CD']:
                z=x['MSGC'][metric]-x[ref][metric]; m=z.mean(); sd=z.std(ddof=1); half=t.ppf(.975,4)*sd/np.sqrt(5)
                rows.append(dict(endpoint=endpoint,reference=ref,metric=metric,mean_pp=m,ci_low=m-half,ci_high=m+half,dz=m/sd if sd>0 else None,**{f'seed_{s}':v for s,v in z.items()}))
    a.output.mkdir(parents=True,exist_ok=True)
    for name,records in [('secondary_method_means.csv',means),('secondary_paired_contrasts.csv',rows)]:
        pd.DataFrame(records).to_csv(a.output/name,index=False,mode='x')
    print(pd.DataFrame(means).round(3).to_string(index=False)); print(pd.DataFrame(rows).query("reference in ['EF','Shuffle','Periodic5'] and metric != 'CD'").iloc[:,:7].round(3).to_string(index=False))
if __name__=='__main__': main()
