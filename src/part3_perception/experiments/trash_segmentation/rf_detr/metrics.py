import numpy as np
from scipy.optimize import linear_sum_assignment
names=("trash_bag","parcel_box","fire_extinguisher","bicycle")
grid=[i/100 for i in range(10,91,5)]

def measures(t):
    tp,fp,fn=t
    return dict(tp=int(tp),fp=int(fp),fn=int(fn),precision=float(tp/max(1,tp+fp)),
                recall=float(tp/max(1,tp+fn)),f1=float(2*tp/max(1,2*tp+fp+fn)))

def summary(records,thresholds,details=False):
    counts=np.zeros((4,3),dtype=int)
    errors=[]
    for row in records:
        gt=np.asarray(row["gt"],dtype=int)
        predicted=np.asarray(row["cls"],dtype=int)
        conf=np.asarray(row["conf"])
        iou=np.asarray(row["iou"]).reshape(len(gt),len(predicted))
        misses=[];false=[]
        for c,thr in enumerate(thresholds):
            expected=np.flatnonzero(gt==c)
            received=np.flatnonzero((predicted==c)&(conf>=thr))
            distance=iou[np.ix_(expected,received)]
            pairs=[]
            if distance.size:
                eligible=distance>=.50
                ii,jj=linear_sum_assignment(np.where(eligible,-1-distance,0.0))
                pairs=[(int(expected[i]),int(received[j])) for i,j in zip(ii,jj) if eligible[i,j]]
            matched={a for a,_ in pairs}
            used={b for _,b in pairs}
            counts[c]+=(len(pairs),len(received)-len(pairs),len(expected)-len(pairs))
            misses.extend(int(i) for i in expected if i not in matched)
            false.extend(int(j) for j in received if j not in used)
        if details and (misses or false):
            errors.append(dict(image=row["image"],hall=row["hall"],condition=row["condition"],gripper=row["gripper"],
                               has_bag=row["has_bag"],misses=misses,false=false))
    return {name:measures(t) for name,t in zip(names,counts)},errors

def tune(records):
    sweep={t:summary(records,[t]*4)[0] for t in grid}
    selected=[]
    for label in names:
        def key(t):
            m=sweep[t][label]
            return (m["f1"],min(m["precision"],m["recall"]),-abs(t-.25))
        selected.append(max(sweep,key=key))
    return selected,summary(records,selected)[0]
