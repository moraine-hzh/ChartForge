"""Compare two exported batches using visible judgements and actual hand reservations."""
from collections import Counter,defaultdict
from pathlib import Path
from statistics import median
import json,sys

def inspect_chart(d):
    counts=Counter()
    t=defaultdict(list)
    step=15000/d['meta']['bpm']
    limit=max(125.001,step*1.004)
    for n in d['notes']:
        if n['type']=='long':
            path=[c for c in n.get('connections',[n,dict(lane=n.get('end_lane',n['lane']),time_ms=n['end_ms'])]) if not c.get('hidden')]
            for i,c in enumerate(path):
                k='start' if not i else 'knot' if i<len(path)-1 else 'lift' if n.get('end_flick') else 'release'
                t[round(c['time_ms'],3)].append((c['lane'],n['hand'],k))
        else:t[round(n['time_ms'],3)].append((n['lane'],n['hand'],n['type']))
    assert sum(map(len,t.values()))==d['meta']['judgement_points']
    groups=sorted(t)
    locks=set()
    last={}
    run=0
    for i,s in enumerate(groups):
        a=t[s]
        assert len(a)<=2 and len(set(b[1] for b in a))==len(a)
        kinds={b[2] for b in a}
        if 'release' in kinds and 'start' in kinds:counts['transfer']+=1
        if 'tap' in kinds and ('slide' in kinds or 'flick' in kinds):counts['split']+=1
        counts['chord']+=len(a)==2
        for l,h,k in a:
            if k in ('knot','lift','release'):
                assert h in locks
                if k!='knot':locks.remove(h)
            else:
                assert h not in locks
                if k=='start':locks.add(h)
            if h in last:
                prev,lane,kind=last[h]
                if s-prev<=2*step+.01 and abs(lane-l)>=3:counts['jump']+=1
                if kind in ('flick','slide','lift') and s-prev<180:counts['short_return']+=1
                if kind in ('flick','slide','lift') and k in ('flick','slide','lift') and s-prev<290:counts['swipe_chain']+=1
                if s-prev<110:counts['tight']+=1
            last[h]=(s,l,k)
        if i and s-groups[i-1]<=limit:
            prior=t[groups[i-1]]
            counts['rapid']+=1
            assert len(prior)==len(a)==1 and a[0][1]!=prior[0][1]
            run+=1
        else:run=0
        if run==3:counts['run4']+=1
        if run==5:counts['run6']+=1
        if run==7:counts['run8']+=1
        if run>=3 and run%4==3:
            points=[t[u][0] for u in groups[i-3:i+1]]
            x,y,z,w=[p[0] for p in points]
            if all(p[2]=='tap' for p in points):
                counts['pivot']+=(x==z)!=(y==w)
                counts['parallel']+=(x-z)*(y-w)>0
        counts['peak_run']=max(counts['peak_run'],run+1)
    assert not locks
    return counts

def compare(root):
    scores=defaultdict(list)
    agg=Counter()
    for f in root.glob('*-*.json'):
        data=json.loads(f.read_text(encoding='utf8'))
        if not data['meta']['tier']:continue
        rr=inspect_chart(data)
        scores[data['meta']['tier']].append(rr)
        agg.update(rr)
    print(root,agg)
    for k,rows in sorted(scores.items()):
        print(k, ' '.join('%s=%s'%(a,sum(q[a] for q in rows)) for a in ['transfer','split','run4','run6','run8','pivot','parallel','jump','short_return','swipe_chain']), 'max run',max(r['peak_run'] for r in rows))
    return agg
if __name__=='__main__':
    for root in sys.argv[1:]:compare(Path(root))
