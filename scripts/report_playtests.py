"""Compare the local rollouts with the unchanged difficulty estimator."""
from pathlib import Path
from collections import defaultdict,Counter
from statistics import median
import json,sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from chartforge.difficulty_predict import predict_level

def measure(d):
    notes=d['notes']
    m=d['meta']
    duration=m['duration_ms']/1000
    times=Counter()
    for n in notes:
        if n['type']=='long':
            pts=[c for c in n.get('connections', [n,dict(time_ms=n['end_ms'])]) if not c.get('hidden')]
            for c in pts:times[round(c['time_ms'],2)]+=1
        else:times[round(n['time_ms'],2)]+=1
    assert sum(times.values())==m['judgement_points']
    assert max(times.values())<=2
    kinds=Counter()
    for n in notes:
        if n['type']!='long': continue
        kinds['holds']+=1
        if times[round(n['time_ms'],2)]==2:kinds['head']+=1
        if times[round(n['end_ms'],2)]==2:kinds['tail']+=1
        pts=[c['lane'] for c in n.get('connections',[n,dict(lane=n.get('end_lane',n['lane']))]) if not c.get('hidden')]
        delta=[round(b-a,3) for a,b in zip(pts,pts[1:])]
        if 0 in delta and any(delta):
            kinds['hybrid']+=1
            kinds['pre' if not delta[0] else 'post' if not delta[-1] else 'inside']+=1
        if len(delta)>2:kinds['multi']+=1
        if max(delta)>0>min(delta):kinds['zig']+=1
        if len(delta)>1 and 0 not in delta and min(delta)*max(delta)>0:kinds['stair']+=1
    pred=predict_level(d)
    gaps=sorted(times)
    return dict(nps=m['judgement_points']/duration,lv=pred['predicted_level'],score=pred['raw_score'],peak=pred['features']['peak_nps_4s'],
        fast=sum(b-a<=max(125.01,15060/m['bpm']) for a,b in zip(gaps,gaps[1:]))/len(times),
        dual=sum(a==2 for a in times.values())/len(times),
        hs=kinds['holds']/duration,swipe=sum(n['type'] in ['flick','slide'] for n in notes)/duration),kinds

def report(folder):
    metrics=defaultdict(list)
    total=Counter()
    by_song=defaultdict(dict)
    for file in Path(folder).glob('*-*.json'):
        chart=json.loads(file.read_text('utf-8'))
        m=chart['meta']
        if m['tier'] is None:continue
        key=m['difficulty'][:2]+m['tier']
        row,c=measure(chart)
        metrics[key].append(row)
        total.update(c)
        by_song[file.name.split('-')[0]+m['difficulty']][m['tier']]=row['nps']
    print(folder,'median',len(by_song))
    for k,rr in sorted(metrics.items()):
        print(k,*('%s=%.2f'%(name,median(r[name] for r in rr)) for name in rr[0]))
    print(total)
    print('tier margins',[(round(min(q),3),round(median(q),3)) for a,b in [('low','mid'),('mid','high')] if (q:=[v[b]-v[a] for v in by_song.values() if b in v and a in v])])
if __name__=='__main__':
    for folder in sys.argv[1:] or ['.work/perf']:report(folder)
