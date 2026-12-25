from pathlib import Path
import argparse, json, zipfile, io
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
p=argparse.ArgumentParser();p.add_argument('--tables',type=Path,required=True);p.add_argument('--archive',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
def read(n):return pd.read_csv(a.tables/n)
def save(fig,n):
 fig.tight_layout();fig.savefig(a.output/(n+'.png'),dpi=300,bbox_inches='tight');fig.savefig(a.output/(n+'.pdf'),bbox_inches='tight');plt.close(fig)
def base(title,x,y):
 f,ax=plt.subplots(figsize=(7.4,4.5));ax.set(title=title,xlabel=x,ylabel=y);return f,ax
r=json.loads((a.tables/'primary_validation_contrasts.json').read_text());f,ax=base('Primary validation contrasts','Effect (percentage points)','Hypothesis');
for i,e in enumerate(['best_val','final_val']):
 s=[v for v in r if v['endpoint']==e];m=np.array([v['mean_pp'] for v in s]);ci=np.array([v['ci95'] for v in s]);ax.errorbar(m,np.arange(3)+(i-.5)*.22,xerr=[m-ci[:,0],ci[:,1]-m],fmt='o',capsize=3,label=['Best validation','Epoch 100'][i])
ax.set_yticks(range(3),['H1: vulnerability','H2: imbalance','H3: error feedback']);ax.axvline(0,ls='--',lw=1);ax.legend();save(f,'01_primary_contrasts')
s=read('secondary_method_means.csv').query("endpoint=='best_val'");f,ax=base('Core validation accuracy','Method','Accuracy (%)');x=np.arange(len(s));
for i,c in enumerate(['head_accuracy','medium_accuracy','tail_accuracy']):ax.bar(x+(i-1)*.25,s[c],.25,label=c.split('_')[0].title())
ax.set_xticks(x,s.method,rotation=25,ha='right');ax.set_ylim(0,100);ax.legend();save(f,'02_group_accuracy')
m=read('mechanism_method_means.csv').set_index('method').loc[['topk','topk_ef','msgc_score','msgc_shuffle','msgc_periodic5','randomk_unscaled']];f,ax=base('Probe gradient energy retention (1% coordinates)','Method','Energy retained (%)');x=np.arange(len(m));ax.bar(x-.18,100*m.head_energy_retention,.36,label='Head');ax.bar(x+.18,100*m.tail_energy_retention,.36,label='Tail');ax.set_xticks(x,['Top-K','EF','MSGC','Shuffle','Periodic-5','Random-K'],rotation=25,ha='right');ax.legend();save(f,'03_probe_energy')
g=read('generalization_means.csv').query("endpoint=='best_val'");f,ax=base('Compression disparity across settings','Disparity (percentage points)','Setting');settings=list(g.setting.unique());
for i,method in enumerate(['Top-K','EF','MSGC']):
 t=g[g.method==method].set_index('setting').reindex(settings);ax.scatter(t.cd,np.arange(len(settings))+(i-1)*.22,label=method)
ax.set_yticks(range(len(settings)),settings);ax.axvline(0,ls='--',lw=1);ax.legend();save(f,'04_generalization')
f,ax=base('Accuracy versus estimated gradient payload','Payload reduction (%)','Tail accuracy (%)');t=g[g.setting.isin(['IR100','10% retention']) & g.method.isin(['Dense','Top-K','EF','MSGC'])].copy();t=t[~((t.setting=='10% retention')&(t.method=='Dense'))];
for _,v in t.iterrows():
 x=0 if v.method=='Dense' else (80 if v.setting=='10% retention' else 98);ax.scatter(x,v['tail']);ax.annotate(v.method+(' (10%)' if x==80 else ''),(x,v['tail']),xytext=(-5, 7 if v.method in ['Dense','MSGC','Top-K'] else -12),textcoords='offset points',ha='right',fontsize=8)
ax.set_xlim(-8,105);ax.set_ylim(20,65);save(f,'05_payload_tradeoff')
c=read('cost_configuration_summary.csv');f,ax=base('Recorded ResNet18 training time','Method','Minutes per 100 epochs');t=c[c.configuration.str.contains('resnet18')].copy();ax.bar(['Dense','MSGC','EF','Top-K'],t.training_sec_mean/60,yerr=t.training_sec_std/60,capsize=3);save(f,'06_recorded_training_time')
v=read('verified_metrics.csv');f,ax=base('Core tail accuracy over training','Epoch','Validation tail accuracy (%)');prefix='results/stage4/local4060_confirm_v1/runs/'
with zipfile.ZipFile(a.archive) as z:
 for method,tag in [('Dense','_a_dense_'),('Top-K','_a_topk_r'),('EF','_a_topk_ef_'),('MSGC','_b_msgc_score_')]:
  ids=v[(v.endpoint=='best_val') & v.run_id.str.startswith('cifar10_ir100_resnet20') & v.run_id.str.contains(tag)].run_id;assert len(ids)==5,(method,len(ids));curves=[]
  for rid in ids:
   d=pd.read_csv(io.BytesIO(z.read(prefix+rid+'/epoch_metrics.csv')));assert list(d.epoch)==list(range(1,101));curves.append(d.val_tail_accuracy.to_numpy()*100)
  ar=np.array(curves);mean=ar.mean(0);sd=ar.std(0,ddof=1);line,=ax.plot(range(1,101),mean,label=method);ax.fill_between(range(1,101),mean-sd,mean+sd,alpha=.12,color=line.get_color())
ax.legend();save(f,'07_tail_training_curves')
