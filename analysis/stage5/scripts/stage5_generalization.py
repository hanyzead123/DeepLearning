import argparse
from pathlib import Path
import pandas as pd
from scipy.stats import t
import numpy as np

def main():
 p=argparse.ArgumentParser(); p.add_argument('metrics'); p.add_argument('output'); a=p.parse_args()
 d=pd.read_csv(a.metrics); out=Path(a.output); out.mkdir(parents=True,exist_ok=True)
 core='cifar10_ir100_resnet20_s4_'; groups={
 'IR100':(core+'a_',core+'a_', '0.01'),
 'IR1 matched':('cifar10_ir1_n11165_resnet20_s4_a_bal_',)*2+('0.01',),
 'IR10':('cifar10_ir10_resnet20_s4_d_',)*2+('0.01',),
 '10% retention':(core+'a_',core+'e_','0.1'),
 'Rank permutation':('cifar10_ir100_perm101_resnet20_s4_f_',)*2+('0.01',),
 'CIFAR100':('cifar100_ir100_resnet20_s4_g_',)*2+('0.01',),
 'ResNet18':('cifar10_ir100_resnet18_s4_h_',)*2+('0.01',)}
 rows=[]; contrasts=[]
 for ep in ['best_val','final_val']:
  def get(c):
   x=d[(d.configuration==c)&(d.endpoint==ep)].set_index('seed').sort_index(); assert len(x)==5 and x.index.is_unique and set(x.index)=={314159,271828,161803,141421,173205}; return x
  cds={}
  for g,(dp,sp,r) in groups.items():
   dense=get(dp+'dense_r1'); methods={'Dense':dense,'Top-K':get(sp+'topk_r'+r),'EF':get(sp+'topk_ef_r'+r)}
   if g=='IR100': methods['MSGC']=get(core+'b_msgc_score_r0.01')
   elif g in ['Rank permutation','CIFAR100','ResNet18']: methods['MSGC']=get(sp+'msgc_r0.01')
   for m,x in methods.items():
    cd=100*((dense.tail_accuracy-x.tail_accuracy)-(dense.head_accuracy-x.head_accuracy)); cds[g,m]=cd
    rows.append(dict(endpoint=ep,setting=g,method=m,balanced=100*x.balanced_accuracy.mean(),head=100*x.head_accuracy.mean(),tail=100*x.tail_accuracy.mean(),cd=cd.mean()))
  def contrast(label,x):
   n=len(x); mean=x.mean(); se=x.std(ddof=1)/np.sqrt(n); h=t.ppf(.975,n-1)*se
   contrasts.append(dict(endpoint=ep,contrast=label,n=n,mean=mean,low=mean-h,high=mean+h))
  for g in groups:
   contrast(g+' Top-K CD',cds[g,'Top-K']); contrast(g+' EF mitigation',cds[g,'Top-K']-cds[g,'EF'])
   if g!='IR100': contrast(g+' minus core Top-K CD',cds[g,'Top-K']-cds['IR100','Top-K'])
   if (g,'MSGC') in cds: contrast(g+' MSGC CD minus EF',cds[g,'MSGC']-cds[g,'EF'])
 pd.DataFrame(rows).to_csv(out/'generalization_means.csv',index=False); pd.DataFrame(contrasts).to_csv(out/'generalization_contrasts.csv',index=False)
 print(pd.DataFrame(rows).round(2).to_string(index=False)); print(pd.DataFrame(contrasts).round(2).to_string(index=False))
if __name__=='__main__': main()
