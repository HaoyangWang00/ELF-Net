"""Regenerate the overall-performance row from per-image scores (CPU only)."""
import argparse, csv, hashlib, json, math
from pathlib import Path
KEYS=('1PE','2PE','MAE','RMSE')
def aggregate(rows):
    if not rows: raise ValueError('Empty metric list')
    if len({(r['sequence'],r['frame']) for r in rows})!=len(rows):raise ValueError('Duplicate frames')
    for r in rows:
        if any(not math.isfinite(float(r[k])) for k in KEYS):raise ValueError('Non-finite metric')
    groups={'Full':rows,'Night':[r for r in rows if r['sequence'].startswith('zurich_city_10_')], 'Day':[r for r in rows if r['sequence'].startswith('zurich_city_11_')]}
    return {g:dict(frames=len(rr),**{k:math.fsum(float(r[k]) for r in rr)/len(rr) for k in KEYS}) for g,rr in groups.items() if rr}
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--csv',type=Path,default=Path(__file__).resolve().parents[1]/'results/reference/table1_per_frame.csv');p.add_argument('--output',type=Path);p.add_argument('--compare',type=Path);p.add_argument('--atol',type=float,default=0.0005);a=p.parse_args()
    report=aggregate(list(csv.DictReader(a.csv.open())))
    print('Group  Frames      1PE      2PE      MAE     RMSE')
    for g,r in report.items():print(f'{g:6} {r["frames"]:6d} '+ ' '.join(f'{r[k]:8.2f}' for k in KEYS))
    if a.output:
        a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(report,indent=2))
    if a.compare:
        expected=json.loads(a.compare.read_text());expected=expected.get('metrics',expected)
        for g,r in expected.items():
            assert report[g]['frames']==r['frames'],f'{g}: frame count differs'
            for k in KEYS:assert abs(report[g][k]-r[k])<=a.atol,(g,k,report[g][k],r[k])
        print(f'PASS: matches reference within {a.atol} (absolute).')
if __name__=='__main__':main()
