"""Run the reviewer workflow: validate -> build -> infer -> report -> compare.

Every invocation performs fresh model inference. Archived measurements are
read only after inference, to check the expected result.
"""
import argparse,csv,datetime,hashlib,json,os,subprocess,sys,time,uuid
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];KEYS=('1PE','2PE','MAE','RMSE')

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--device',default='cuda:0');p.add_argument('--mode',choices=['full','smoke'],default='full')
    p.add_argument('--output',type=Path);p.add_argument('--data-root',type=Path,default=ROOT.parent/'dataset/dsec_eval')
    p.add_argument('--batch-size',type=int,default=4);p.add_argument('--workers',type=int,default=4)
    p.add_argument('--skip-build',action='store_true',help='Use an extension already built for this environment')
    a=p.parse_args();out=(a.output or ROOT/'results/runs'/f'{a.mode}_{datetime.datetime.now():%Y%m%d_%H%M%S}_{uuid.uuid4().hex[:6]}').resolve()
    if out.exists():p.error('Use a new output directory: '+str(out))
    out.mkdir(parents=True);started=time.monotonic();steps=[]
    def run(name,command):
        print('\n'+name,flush=True);step=dict(name=name,command=command);steps.append(step);start=time.monotonic()
        with (out/(name+'.log')).open('w') as log:
            process=subprocess.Popen(command,cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,env=os.environ.copy())
            try:
                for line in process.stdout:
                    log.write(line);log.flush()
                    if line.startswith(('PROGRESS','PASS','checked','Group','Full','Night','Day','Wrote','{','Environment')):print(line.rstrip(),flush=True)
                result=process.wait()
            except BaseException:
                process.terminate();process.wait();raise
        step.update(exit_code=result,elapsed_seconds=time.monotonic()-start)
        if result:raise RuntimeError(f'{name} failed; read {out/(name+".log")}')
    manifest=dict(mode=a.mode,status='running',started_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),python=sys.executable,output=str(out),steps=steps)
    try:
        run('00_dependencies',[sys.executable,'tools/check_dependencies.py'])
        run('01_dataset',[sys.executable,str(ROOT.parent/'dataset/verify.py'),'--root',str(a.data_root.resolve()),'--hash'])
        expected=json.loads((ROOT/'checkpoints/manifest.json').read_text())
        checkpoint=ROOT/'checkpoints'/expected['file']
        with checkpoint.open('rb') as f:ck_hash=hashlib.file_digest(f,'sha256').hexdigest()
        if ck_hash!=expected['sha256']:raise ValueError('Wrong checkpoint SHA-256')
        manifest['checkpoint_sha256']=ck_hash
        if not a.skip_build:run('02_build',[sys.executable,'ops/setup.py','build_ext','--inplace'])
        run('03_environment',[sys.executable,'tools/check_environment.py'])
        cmd=[sys.executable,'evaluate.py','--device',a.device,'--data-root',str(a.data_root.resolve()),'--output',str(out/'inference'),'--batch-size',str(a.batch_size),'--workers',str(a.workers),'--save-examples']
        if a.mode=='smoke':cmd+=['--split',str(ROOT.parent/'dataset/splits/demo.txt')]
        run('04_inference',cmd)
        run('05_report',[sys.executable,'tools/report.py','--csv',str(out/'inference/per_frame.csv'),'--output',str(out/'table1.json')])
        measured=json.loads((out/'inference/metrics.json').read_text());reference=json.loads((ROOT/'results/reference/table1.json').read_text());table=json.loads((out/'table1.json').read_text())
        entries=[line.strip() for line in (ROOT.parent/'dataset/splits'/('test.txt' if a.mode=='full' else 'demo.txt')).read_text().splitlines() if line.strip()]
        rows=list(csv.DictReader((out/'inference/per_frame.csv').open()))
        assert measured['complete'] and len(rows)==len(entries)==measured['completed_frames']
        assert [(r['sequence'],r['frame']) for r in rows]==[(e.split('/')[0],Path(e).stem) for e in entries]
        comparison=[]
        if a.mode=='full':
            for group,expected_group in reference['metrics'].items():
                assert table[group]['frames']==expected_group['frames']
                for key in KEYS:
                    actual=table[group][key];expected_value=expected_group[key]
                    comparison.append(dict(group=group,metric=key,actual=actual,reference=expected_value,difference=actual-expected_value,tolerance=0.0005,within_tolerance=abs(actual-expected_value)<=0.0005,same_two_decimals=f'{actual:.2f}'==f'{expected_value:.2f}'))
        (out/'comparison.json').write_text(json.dumps(comparison,indent=2))
        with (out/'table1.csv').open('w') as f:
            w=csv.DictWriter(f,fieldnames=['group','frames',*KEYS]);w.writeheader()
            for group,vals in table.items():w.writerow(dict(group=group,**vals))
        md=['# ELF-Net — '+('Full Overall Performance' if a.mode=='full' else 'Six-frame smoke test (not the full paper result)'),'', '| Group | Frames | 1PE (%) | 2PE (%) | MAE (px) | RMSE (px) |','|---|---:|---:|---:|---:|---:|']
        for group,v in table.items():md.append('| '+group+' | '+str(v['frames'])+' | '+' | '.join(f'{v[k]:.2f}' for k in KEYS)+' |')
        md+=['','These scores were computed by fresh frozen-network inference.','Full precision and reference differences: `table1.json` and `comparison.json`.']
        (out/'REPORT.md').write_text('\n'.join(md)+'\n')
        run('06_examples',[sys.executable,'tools/render_examples.py','--inference',str(out/'inference'),'--data-root',str(a.data_root.resolve()),'--output',str(out/'examples')])
        if comparison and not all(x['within_tolerance'] and x['same_two_decimals'] for x in comparison):raise RuntimeError('Inference finished, but paper comparison failed; inspect comparison.json')
        manifest.update(status='PASS',frames=len(rows),full_paper_result_reproduced=a.mode=='full',elapsed_seconds=time.monotonic()-started)
    except BaseException as exc:
        manifest.update(status='FAIL',error=str(exc),elapsed_seconds=time.monotonic()-started)
        (out/'workflow.json').write_text(json.dumps(manifest,indent=2));raise
    (out/'workflow.json').write_text(json.dumps(manifest,indent=2))
    print(f'\nPASS: {a.mode} workflow, {len(rows)} freshly inferred frames. Report: {out/"REPORT.md"}',flush=True)
if __name__=='__main__':main()
