"""Render actual inference examples using the existing OpenCV dependency."""
import argparse,csv,json
from pathlib import Path
import cv2,numpy as np

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--inference',type=Path,required=True);p.add_argument('--data-root',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    rows={(r['sequence'],r['frame']):r for r in csv.DictReader((a.inference/'per_frame.csv').open())};index=[]
    def colour(image,valid=None):
        out=cv2.applyColorMap(np.uint8(np.clip(image,0,80)*255/80),cv2.COLORMAP_TURBO)
        if valid is not None:out[~valid]=0
        return out
    def panel(image,label):
        bar=np.full((44,image.shape[1],3),245,np.uint8);cv2.putText(bar,label,(12,29),cv2.FONT_HERSHEY_SIMPLEX,.65,(25,40,40),1,cv2.LINE_AA);return np.vstack([bar,image])
    for file in sorted((a.inference/'predictions').glob('*/*.npy')):
        seq=file.parent.name;frame=file.stem;row=rows[(seq,frame)];base=a.data_root/seq
        event=cv2.imread(str(base/'flow-img'/f'{frame}.png'))
        sparse=cv2.imread(str(base/'disparity/raw'/f'{frame}.png'),-1).astype(np.float32)/256
        gt=cv2.imread(str(base/'disparity/event'/f'{2*int(frame):06d}.png'),-1).astype(np.float32)/256
        prediction=np.load(file)
        collage=np.vstack([np.hstack([panel(event,'Event representation'),panel(colour(sparse,sparse>0),'Sparse LiDAR input')]),np.hstack([panel(colour(prediction),'ELF-Net prediction'),panel(colour(gt,gt>0),'DSEC evaluation reference')])])
        legend=np.full((40,collage.shape[1],3),245,np.uint8)
        cv2.putText(legend,'Shared disparity display: 0 to 80 px (scoring uses raw values)',(15,27),cv2.FONT_HERSHEY_SIMPLEX,.6,(25,40,40),1,cv2.LINE_AA)
        collage=np.vstack([collage,legend])
        filename=f'{seq}_{frame}.png';assert cv2.imwrite(str(a.output/filename),collage)
        index.append(dict(sequence=seq,frame=frame,image=filename,MAE=float(row['MAE']),RMSE=float(row['RMSE'])))
    if not index:raise ValueError('No example predictions found; use evaluate.py --save-examples')
    (a.output/'index.json').write_text(json.dumps(index,indent=2))
    (a.output/'README.md').write_text('Actual frozen-network inference examples. Colors show disparity in [0,80] pixels; invalid reference pixels are black. Display clipping does not enter metric computation. Per-image scores are in index.json.\n')
    print(f'Wrote {len(index)} example figures to {a.output}')
if __name__=='__main__':main()
