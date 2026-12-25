// Portable ZIP builder using only Node stdlib; no PowerShell execution-policy changes.
import fs from 'node:fs';
import path from 'node:path';
import crypto from 'node:crypto';
import zlib from 'node:zlib';
import {execFileSync} from 'node:child_process';
const root=path.resolve(import.meta.dirname,'../..'); process.chdir(root);
execFileSync(process.execPath,['deployment/stage4/audit_static.mjs'],{stdio:'inherit'});
const sha=b=>crypto.createHash('sha256').update(b).digest('hex');
const walk=p=>fs.readdirSync(p,{withFileTypes:true}).flatMap(e=>e.isDirectory()?walk(`${p}/${e.name}`):[`${p}/${e.name}`]);
const original=JSON.parse(fs.readFileSync('evidence/stage4_final_pre_edit_20261208/deployment_stage4/PACKAGE_MANIFEST.json'));
const paths=[...new Set([
 ...original.files.map(r=>r.path),
 ...fs.readdirSync('deployment/stage4',{withFileTypes:true}).filter(e=>e.isFile()&&e.name!=='PACKAGE_MANIFEST.json'&&!e.name.includes('.local.')).map(e=>'deployment/stage4/'+e.name),
 'SERVER_QUICK_START.md','SERVER_READINESS_REPORT.md','TINY_IMAGENET_LT_ASSESSMENT.md','OFFLINE_TRANSFER.md',
 ...walk('logs/stage4/final_preparation_20261208'),
 ...walk('evidence/stage4_final_pre_edit_20261208').filter(p=>!p.includes('__pycache__'))
])].sort();
const rows=paths.map(p=>({path:p,size_bytes:fs.statSync(p).size,sha256:sha(fs.readFileSync(p))}));
const mp='deployment/stage4/PACKAGE_MANIFEST.json';
const manifest={status:'PREPARED_RUNTIME_VERIFICATION_BLOCKED',training_source_sha256:original.training_source_sha256,files:rows,self_hash:'Bind using external ZIP SHA256; this manifest excludes itself.'};
fs.writeFileSync(mp,JSON.stringify(manifest,null,2)+'\n');
paths.push(mp);
const output=process.argv[2]||`stage4_server_final_${Date.now()}.zip`;
if(fs.existsSync(output))throw Error('Refuse ZIP overwrite');
const table=Array.from({length:256},(_,i)=>{let c=i;for(let j=0;j<8;j++)c=(c&1)?0xedb88320^(c>>>1):c>>>1;return c>>>0});
const crc=b=>{let c=0xffffffff;for(const v of b)c=table[(c^v)&255]^(c>>>8);return (c^0xffffffff)>>>0};
const locals=[],central=[],entries=[];let offset=0;
const day=((2026-1980)<<9)|(12<<5)|8;
for(const p of paths){
 const raw=fs.readFileSync(p),name=Buffer.from(p),compressed=zlib.deflateRawSync(raw,{level:9}),checksum=crc(raw);
 if(raw.length>=0xffffffff||offset>=0xffffffff)throw Error('ZIP64 needed');
 const local=Buffer.alloc(30);local.writeUInt32LE(0x04034b50);local.writeUInt16LE(20,4);local.writeUInt16LE(0x800,6);local.writeUInt16LE(8,8);local.writeUInt16LE(day,12);local.writeUInt32LE(checksum,14);local.writeUInt32LE(compressed.length,18);local.writeUInt32LE(raw.length,22);local.writeUInt16LE(name.length,26);
 const cd=Buffer.alloc(46);cd.writeUInt32LE(0x02014b50);cd.writeUInt16LE(20,4);cd.writeUInt16LE(20,6);cd.writeUInt16LE(0x800,8);cd.writeUInt16LE(8,10);cd.writeUInt16LE(day,14);cd.writeUInt32LE(checksum,16);cd.writeUInt32LE(compressed.length,20);cd.writeUInt32LE(raw.length,24);cd.writeUInt16LE(name.length,28);cd.writeUInt32LE(offset,42);
 locals.push(local,name,compressed);central.push(cd,name);entries.push({path:p,offset,sha256:sha(raw),crc:checksum});offset+=30+name.length+compressed.length;
}
const centralBytes=Buffer.concat(central),end=Buffer.alloc(22);
if(paths.length>=65535)throw Error('ZIP64 needed');
end.writeUInt32LE(0x06054b50);end.writeUInt16LE(paths.length,8);end.writeUInt16LE(paths.length,10);end.writeUInt32LE(centralBytes.length,12);end.writeUInt32LE(offset,16);
const bytes=Buffer.concat([...locals,centralBytes,end]);fs.writeFileSync(output,bytes,{flag:'wx'});
const disk=fs.readFileSync(output);
for(const e of entries){const o=e.offset,n=disk.readUInt16LE(o+26),size=disk.readUInt32LE(o+18),start=o+30+n;const raw=zlib.inflateRawSync(disk.subarray(start,start+size));if(sha(raw)!==e.sha256||crc(raw)!==e.crc)throw Error(`Archived bytes mismatch: ${e.path}`)}
const identity={zip:path.basename(output),sha256:sha(disk),size_bytes:disk.length,files:paths.length,package_manifest_sha256:sha(fs.readFileSync(mp)),training_authorized:false,heldout_authorized:false,runtime_verified:false,archive_member_hash_verification:'passed'};
fs.writeFileSync(output+'.identity.json',JSON.stringify(identity,null,2)+'\n',{flag:'wx'});
fs.writeFileSync(output+'.sha256',`${identity.sha256}  ${path.basename(output)}\n`,{flag:'wx'});
console.log(JSON.stringify(identity,null,2));
