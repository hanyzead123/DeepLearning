"""Usage: python stage5_costs.py ANALYSIS_ZIP OUTPUT_DIR"""
import csv,json,sys,zipfile
from pathlib import Path
import pandas as pd
import numpy as np

def main():
 out=Path(sys.argv[2]);out.mkdir(parents=True,exist_ok=True)
 b='results/stage4/local4060_confirm_v1/'
 rows=[]
 with zipfile.ZipFile(sys.argv[1]) as z:
  assert z.testzip() is None
  def j(p): return json.loads(z.read(p))
  def c(p): return pd.read_csv(z.open(p))
  runs=j(b+'assignment.json')['runs'];assert len(runs)==145 and len({r['run_id'] for r in runs})==145
  for r in runs:
   rid=r['run_id'];p=b+'runs/'+rid+'/';m=j(p+'metadata.json');t=j(p+'timing.json');a=c(p+'communication_metrics.csv');v=c(p+'resource_metrics.csv')
   assert j(p+'status.json')['status']=='completed' and m['validation_only']
   assert list(a.epoch)==list(v.epoch)==list(range(1,101))
   assert (a.dim==m['total_trainable_parameters']).all() and (a.num_workers==1).all()
   assert (a.dense_reference_bytes_per_worker==4*a.dim).all()
   assert (a.per_worker_bytes_per_step==np.where(a.is_dense,4*a.dim,8*a.selected_count+16)).all(), (rid,a.iloc[0].to_dict())
   assert (a.epoch_estimated_bytes==a.steps_in_epoch*a.per_worker_bytes_per_step).all()
   assert (a.cumulative_estimated_bytes==a.epoch_estimated_bytes.cumsum()).all()
   steps=a.steps_in_epoch.sum();payload=a.epoch_estimated_bytes.sum();dense=(a.steps_in_epoch*a.dense_reference_bytes_per_worker).sum()
   rows.append(dict(run_id=rid,configuration=rid.rsplit('_s',1)[0],seed=m['seed'],tier=r['tier'],model=m['model'],dataset=m['dataset'],method=m['method'],retention=m['retention_ratio'],parameters=m['total_trainable_parameters'],steps=steps,bytes_per_step=payload/steps,payload_bytes=payload,dense_reference_bytes=dense,payload_factor=dense/payload,payload_reduction_pct=100*(1-payload/dense),training_sec=t['cumulative_training_sec'],active_sec=t['active_execution_sec'],active_history_complete=t['active_history_complete'],peak_allocated_mib=v.peak_gpu_memory_allocated_mb.max(),peak_reserved_mib=v.peak_gpu_memory_reserved_mb.max(),compression_host_ms=np.average(v.compression_time_ms_mean,weights=a.steps_in_epoch),decompression_host_ms=np.average(v.decompression_time_ms_mean,weights=a.steps_in_epoch),extra_compute_host_ms=np.average(v.extra_compute_time_ms_mean,weights=a.steps_in_epoch)))
 d=pd.DataFrame(rows);assert d.groupby('configuration').seed.nunique().eq(5).all() and d.configuration.nunique()==29
 d.to_csv(out/'cost_seed_metrics.csv',index=False)
 metrics=['parameters','steps','bytes_per_step','payload_bytes','dense_reference_bytes','payload_factor','payload_reduction_pct','training_sec','active_sec','peak_allocated_mib','peak_reserved_mib','compression_host_ms','decompression_host_ms','extra_compute_host_ms']
 g=d.groupby('configuration')[metrics].agg(['mean','std']);g.columns=['_'.join(x) for x in g.columns];g.to_csv(out/'cost_configuration_summary.csv')
 print(d.groupby('configuration')[['parameters','bytes_per_step','payload_factor','training_sec','active_sec','peak_allocated_mib','extra_compute_host_ms']].mean().to_string());print('total training hours',d.training_sec.sum()/3600,'active hours',d.active_sec.sum()/3600,'complete',d.active_history_complete.value_counts().to_dict())
if __name__=='__main__':main()
