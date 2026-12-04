"""Run C123 without changing the common training or evaluation code."""
import argparse, hashlib, json, subprocess, sys, time
from pathlib import Path
from protocol import ROOT, DATA, CONFIG, read_split, read_json, read_jsonl, save_json, save_jsonl, user_prompt

PLAN=read_json(ROOT/'configs/C123.json')
def sha(path):
    with path.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()

def check(stage):
    folder=ROOT/'data/teachers'/stage/'sft'
    splits={k:read_split(DATA,k,'full') for k in ('train','validation','test')}
    for k, rows in splits.items():
        assert len({r['question'].strip() for r in rows})==len(rows), f'duplicates: {k}'
    sets=[{r['question'].strip() for r in rows} for rows in splits.values()]
    assert not any(a&b for i,a in enumerate(sets) for b in sets[i+1:]), 'split leakage'
    source=read_split(DATA,'train',stage)
    ids=[r['id'] for r in source]
    aligned=read_json(folder/'alignment.json')
    assert aligned['included_ids']==ids and aligned['n_sft']==len(ids), 'unexpected aligned subset'
    manifest={}
    for t in 'ABC':
        p=folder/f'teacher_{t}.jsonl'; rows=read_jsonl(p)
        assert [r['prompt_id'] for r in rows]==ids, f'ID mismatch {t}'
        assert all(r['prompt']==user_prompt(s['question']) and r['response'].strip() for r,s in zip(rows,source,strict=True)), f'prompt mismatch {t}'
        manifest[t]=sha(p)
    return folder/'teacher_C.jsonl',manifest

def main():
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument('--stage',choices=['pilot','full'],default='full'); parser.add_argument('--check-only',action='store_true'); args=parser.parse_args()
    source, hashes=check(args.stage); print('Verified aligned data:',hashes,flush=True)
    if args.check_only: return
    import torch
    if not torch.cuda.is_available(): raise RuntimeError('Enable a GPU runtime before training.')
    out=ROOT/'results'/('C123' if args.stage=='full' else 'C123-pilot')
    if out.exists(): raise RuntimeError(f'{out} exists; preserve or rename the previous attempt before rerunning.')
    out.mkdir(); train_out=out/'train_output'; val=out/'validation.jsonl'
    save_jsonl(val,[{'prompt':user_prompt(r['question']),'response':'#### '+r['reference_answer']} for r in read_split(DATA,'validation',args.stage)])
    cmd=[sys.executable,'-u',str(ROOT/'train.py'),'--train-file',str(source),'--validation-file',str(val),'--output-dir',str(train_out),'--model',PLAN['student'],'--revision',PLAN['revision'],'--seed','123','--max-length','512','--epochs','2','--batch-size','2','--gradient-accumulation-steps','8','--learning-rate','0.0002','--lora-rank','8','--lora-alpha','16']
    if args.stage=='pilot': cmd+=['--max-steps','1']
    save_json(out/'input_manifest.json',{'stage':args.stage,'dataset_sha256':hashes,'splits':CONFIG['data'],'train_script_sha256':sha(ROOT/'train.py'),'command':cmd})
    started=time.time()
    with (out/'run.log').open('w',encoding='utf8') as log:
        p=subprocess.Popen(cmd,cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf8',errors='replace')
        for line in p.stdout: print(line,end='',flush=True); log.write(line); log.flush()
        rc=p.wait()
    save_json(out/'attempt.json',{'returncode':rc,'elapsed_seconds':time.time()-started})
    if rc: raise SystemExit(rc)
    for item in train_out.iterdir():
        item.rename(out/item.name)
    train_out.rmdir()
    assert (out/'adapter/adapter_model.safetensors').is_file()
    print('Training completed; run evaluation next.',flush=True)
if __name__=='__main__': main()
