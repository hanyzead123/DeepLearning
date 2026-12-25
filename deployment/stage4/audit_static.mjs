// Independent byte/inventory checks available even when Python cannot start.
import fs from 'node:fs';
import path from 'node:path';
import crypto from 'node:crypto';
const root=path.resolve(import.meta.dirname,'../..'); process.chdir(root);
const read=p=>fs.readFileSync(p), json=p=>JSON.parse(read(p)), sha=b=>crypto.createHash('sha256').update(b).digest('hex');
const walk=p=>fs.readdirSync(p,{withFileTypes:true}).flatMap(e=>e.isDirectory() ? walk(`${p}/${e.name}`) : [`${p}/${e.name}`]);
const assert=(b,m)=>{if(!b) throw Error(m)};
const files=[...walk('src'),...walk('scripts')].filter(p=>p.endsWith('.py')).sort();
const hash=crypto.createHash('sha256'); for(const p of files) hash.update(p).update(read(p));
const source=hash.digest('hex'); assert(source==='717070920cc0e6f7fce3e9e4f70cc79dc13b3ea7cc079062ef51949c9490a10e','Training source changed');
const old=json('evidence/stage4_final_pre_edit_20261208/deployment_stage4/PACKAGE_MANIFEST.json');
const changes=[]; for(const r of old.files){if(sha(read(r.path))!==r.sha256) changes.push(r.path)}
assert(changes.every(p=>p.startsWith('deployment/stage4/')||['SERVER_DEPLOYMENT.md','MANUAL_RUN_STAGE4.md'].includes(p)),`Unexpected prior-package change: ${changes}`);
const seeds=[314159,271828,161803,141421,173205];
const counts={a_core:30,b_msgc_controls:20,c_class_balanced:10,d_ir10:15,e_retention:10,f_permutation:20,g_cifar100:20,h_resnet18:20};
const inventory=[];
for(const [tier,count] of Object.entries(counts)){
  const text=read(`configs/stage4/${tier}.yaml`).toString();
  const blocks=text.split(/\r?\nruns:\r?\n/)[1].split(/  - dataset: /).slice(1);
  const rows=[];
  for(const block of blocks){
    const dataset=JSON.parse(block.split(/\r?\n/)[0]);
    const field=n=>block.match(new RegExp(`    ${n}: (.+)`))[1].trim();
    const array=n=>field(n).slice(1,-1).split(',').map(x=>x.trim().replaceAll('"',''));
    assert(JSON.stringify(array('seeds').map(Number))===JSON.stringify(seeds),'Fresh seeds mismatch');
    const model=field('model'); const tag=field('tag').replace(/^'|'$/g,'');
    for(const method of array('methods')) for(const ret of (method==='dense'?[1]:array('retention_ratios').map(Number))) for(const seed of seeds){
      const ds=dataset;
      const id=`${ds.name}_ir${ds.imbalance_ratio}${ds.balanced_total_size?`_n${ds.balanced_total_size}`:''}${ds.permute_classes?`_perm${ds.permute_seed}`:''}_${model}_${tag.replace('{ret:g}',String(ret))}_s${seed}`;
      rows.push({tier,run_id:id,dataset,model,method,retention:ret,seed});
    }
  }
  assert(rows.length===count,`${tier}: count mismatch`); inventory.push(...rows);
}
assert(inventory.length===145&&new Set(inventory.map(r=>r.run_id)).size===145,'Matrix identity collision');
const required=['cifar10_ir100_seed42','cifar10_ir1_seed42_n11165','cifar10_ir10_seed42','cifar10_ir100_seed42_perm101','cifar100_ir100_seed42'];
// Python json.dumps(sort_keys=True) canonicalization for these integer/string split objects.
function canonical(v){if(Array.isArray(v))return '['+v.map(canonical).join(', ')+']';if(v&&typeof v==='object')return '{'+Object.keys(v).sort().map(k=>JSON.stringify(k)+': '+canonical(v[k])).join(', ')+'}';return JSON.stringify(v)}
const splits=[];
for(const name of required){
 const dir=`data/manifests/${name}`;const m=json(`${dir}/dataset_manifest.json`), tr=json(`${dir}/train_indices.json`),val=json(`${dir}/validation_indices.json`),mapping=json(`${dir}/class_mapping.json`);
 const vals=new Set(val);
 assert(new Set(tr).size===tr.length&&vals.size===val.length&&!tr.some(i=>vals.has(i)),'Split collision');
 const h=sha(canonical({train_indices:tr,val_indices:val,class_mapping:mapping})).slice(0,16);
 assert(h===m.manifest_sha256,`Immutable split hash mismatch ${name}`);splits.push({name,hash:h,train:tr.length,validation:val.length});
}
for(const name of ['approval.template.json','heldout_release.template.json']){const a=json(`deployment/stage4/${name}`);assert(a.approved!==true&&a.held_out_test_authorized!==true,'Authorization enabled')}
const raw=['data/raw/cifar-10-batches-py/batches.meta',...[1,2,3,4,5].map(n=>`data/raw/cifar-10-batches-py/data_batch_${n}`),'data/raw/cifar-100-python/meta','data/raw/cifar-100-python/train'];
const rawManifest={note:'Training and metadata file hashes only. No official test array loaded.',required_manifests:required,files:raw.map(p=>({path:p,size_bytes:fs.statSync(p).size,sha256:sha(read(p))}))};
const result={status:'STATIC_CHECKS_PASSED_NOT_RUNTIME_VERIFIED',source_sha256:source,source_files:files.length,tiers:counts,runs:145,epochs:14500,seeds,splits,changed_prior_package_files:changes,note:'Node inventory enumeration is independent of Python expansion. Python tests and Linux execution are NOT certified by this receipt.'};
const out='logs/stage4/final_preparation_20261208';fs.mkdirSync(out,{recursive:true});
fs.writeFileSync(`${out}/static_audit.json`,JSON.stringify(result,null,2)+'\n');
if(process.argv.includes('--prepare')){
 fs.writeFileSync('deployment/stage4/RAW_TRAIN_MANIFEST.json',JSON.stringify(rawManifest,null,2)+'\n');
 fs.writeFileSync('deployment/stage4/MATRIX_INVENTORY.json',JSON.stringify({status:'PROPOSED_NOT_AUTHORIZED',note:result.note,runs:inventory},null,2)+'\n');
}
console.log(JSON.stringify(result,null,2));
