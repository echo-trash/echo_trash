import argparse
import json
import time
from pathlib import Path
import numpy as np
import torch
from rfdetr import RFDETRSegLarge
from metrics import names, summary, tune

here = Path(__file__).resolve().parent
parser = argparse.ArgumentParser()
parser.add_argument('--data', type=Path, default=here/'dataset')
parser.add_argument('--weights', type=Path, default=here/'runs/checkpoint_best_total.pth')
args = parser.parse_args()
dataset = args.data.resolve()
model = RFDETRSegLarge(pretrain_weights=str(args.weights.resolve()))
def infer(rows,dataset):
    records=[]
    elapsed=[]
    for row in rows:
        path=dataset/'images'/row['split']/row['image']
        torch.cuda.synchronize()
        start=time.perf_counter()
        pred=model.predict(str(path),threshold=.08)
        torch.cuda.synchronize()
        elapsed.append((time.perf_counter()-start)*1000)
        with np.load(dataset/'truth'/row['split']/path.with_suffix('.npz').name) as data:
            gt=data['classes'].tolist()
            masks=np.unpackbits(data['masks'],axis=1).reshape(-1,480,640).astype(bool)
        labels=[names.index(str(n)) for n in pred.data.get('class_name',[])]
        assert len(labels)==len(pred)
        overlaps=np.zeros((len(gt),len(labels)))
        if labels:
            for index, mask in enumerate(pred.mask):
                overlaps[:,index]=(masks & mask).sum((1,2))/np.maximum((masks | mask).sum((1,2)),1)
        records.append(dict(row,gt=gt,cls=labels,conf=pred.confidence.tolist() if labels else [],iou=overlaps.tolist()))
    return records,elapsed[10:]
validation,_=infer(json.loads((dataset/'val_manifest.json').read_text()),dataset)
thresholds,val=tune(validation)
test,elapsed=infer(json.loads((dataset/'test_manifest.json').read_text()),dataset)
metrics,errors=summary(test,thresholds,True)
groups={}
for name in ('bike','boxes','extinguisher','open','wall','empty'):
    rows=[r for r in test if (not r['has_bag'] if name=='empty' else r['condition']==name)]
    groups[name]=summary(rows,thresholds)[0]['trash_bag']
result=dict(model='RF-DETR-Seg-L',resolution=504,thresholds=thresholds,val=val,test=metrics,
    bag_groups=groups,milliseconds=dict(median=float(np.median(elapsed)),p95=float(np.percentile(elapsed,95))),errors=errors)
temp=here/'results.tmp'
temp.write_text(json.dumps(result,indent=2))
temp.replace(here/'results.json')
print(metrics,groups,flush=True)

lines = ["# RF-DETR-Seg-L 시험 결과", "", "| 클래스 | 정밀도 | 재현율 | 마스크 F1 | 정탐 | 오탐 | 미탐 |",
         "|---|---:|---:|---:|---:|---:|---:|"]
for name, row in metrics.items():
    lines.append(f"| {name} | {row['precision']:.2%} | {row['recall']:.2%} | {row['f1']:.2%} | {row['tp']} | {row['fp']} | {row['fn']} |")
bike = groups['bike']
lines.extend(["", f"자전거 조건 봉투 정탐 / 오탐 / 미탐  {bike['tp']} / {bike['fp']} / {bike['fn']}"])
(here/'시험 결과.md').write_text("\n".join(lines)+"\n")
