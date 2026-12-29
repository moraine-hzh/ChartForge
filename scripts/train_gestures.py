"""Fit compact play-style weights from the handoff's LOCAL event arrays.

No network. Only pooled coefficients and histograms are published. No filenames,
song IDs, audio, chart fragments or song-specific weights leave this training step.
Run from the repository root. NumPy suffices. Five folds keep each song together.
"""
from pathlib import Path
from collections import Counter, defaultdict
import json
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT/'data'/'official_charts'
DIFF = ['easy','normal','hard','expert','special']
LENGTHS = [2,4,6,8,10,12,14,16]  # ticks per hold, 4 ticks per beat
CLASSES = ['green','swipe','pair','chord']

def arrangement_priors():
    """Measure burst length and overlapping voices. Learn where a sustained
    phrase takes two hands. Mask all notes inside the candidate interval."""
    examples=[]
    buckets=defaultdict(list)
    shapes=defaultdict(Counter)
    for item in json.loads((DATA/'manifest.json').read_text('utf8'))['charts']:
        diff=item['difficulty'].upper()
        if diff not in ('SPECIAL','EXPERT') or item['level']>30:continue
        tier='low' if item['level']<27 else 'mid' if item['level']<29 else 'high'
        starts=set()
        holds=[]
        for n in json.loads((DATA/item['file']).read_text('utf8')):
            pts=[c for c in n.get('connections',[]) if not c.get('hidden')]
            if len(pts)>=2:
                a,b=pts[0],pts[-1]
                holds.append((round(a['beat']*4),round(b['beat']*4),a['lane'],b['lane']))
                starts.add(round(a['beat']*4))
            elif n['type'] in ('Single','Directional'):
                starts.add(round(n['beat']*4))
        if not starts:continue
        heads=sorted(starts)
        rapid=sum(y-x==1 for x,y in zip(heads,heads[1:]))/max(1,len(heads)-1)
        duet=0
        hs=sorted(holds)
        stats=shapes[diff]
        for i,(a,b,u,v) in enumerate(hs):
            if i and hs[i-1][0]==a or b-a<4:continue
            partners=[h for h in hs[i+1:] if h[0]<b and min(h[1],b)-h[0]>=3]
            label=bool(partners)
            phase=a%16
            x=[1,tier=='mid',tier=='high',diff=='SPECIAL',(item['bpm']-160)/60,
               phase==0,phase%4==0,phase>=8,b-a>=6,b-a>=8,b-a>=12,
               a-1 in starts,a-2 in starts,a-4 in starts,b+1 in starts,b+2 in starts,
               sum(a-j in starts for j in range(3,9))/6,
               sum(b+j in starts for j in range(3,9))/6]
            examples.append((item['id'],x,label))
            if label:
                duet+=1
                c,d,r,s=partners[0]
                stats['total']+=1
                stats['stagger']+=c!=a or b!=d
                stats['parallel']+=(v-u)*(s-r)>0
                stats['anchor']+=bool(v-u)!=bool(s-r)
                stats['mirror']+=(v-u)*(s-r)<0
                stats['short']+=min(b,d)-max(a,c)<8
        buckets[diff+tier].append([rapid,duet*16/max(1,heads[-1]-heads[0])])
    ids,x,y=zip(*examples)
    x=np.array(x,float);y=np.array(y,float)[:,None]
    base=np.zeros_like(y);pred=np.zeros_like(y)
    for fold in range(5):
        test=np.array(ids)%5==fold
        for out,k in [(base,5),(pred,x.shape[1])]:
            w=fit(x[~test,:k],y[~test])
            out[test]=1/(1+np.exp(-x[test,:k]@w))
    print('Duet holdouts',len(examples),'positives',int(y.sum()),loss(y,base),loss(y,pred))
    result={'pair':fit(x,y)[:,0].round(5).tolist()}
    for name,rows in buckets.items():
        rapid,duets=np.median(rows,axis=0)
        result[name]={'rapid':round(float(rapid),4),'duets':round(float(duets),4)}
        print('role',name,result[name])
    for name,counts in shapes.items():
        result[name]={k:round((counts[k]+1)/(counts['total']+2),4)
                      for k in ('anchor','parallel','mirror','stagger','short')}
        print('duets',name,dict(counts),result[name])
    return result

def phrase_priors():
    """Two new heads predict pickups and two-hand accents from surrounding
    attacks. Exclude the target tick from every feature. Use song-held-out
    folds, including for mirrored or different-difficulty versions."""
    examples={'pickup':[],'accent':[]}
    styles=defaultdict(Counter)
    for item in json.loads((DATA/'manifest.json').read_text('utf8'))['charts']:
        diff=item['difficulty'].upper()
        if diff not in ('SPECIAL','EXPERT') or item['level']>30:continue
        t=0 if item['level']<27 else 1 if item['level']<=28 else 2
        key=diff+['low','mid','high'][t]
        totals=styles[key]
        groups=defaultdict(list)
        tails=set()
        for e in json.loads((DATA/item['file']).read_text('utf8')):
            if e['type'] in ('Single','Directional'):
                kind='swipe' if e['type']=='Directional' or e.get('flick') else 'tap'
                groups[round(4*e['beat'])].append((kind,e['lane']))
            elif e['type'] in ('Long','Slide'):
                a,b=e['connections'][0],e['connections'][-1]
                groups[round(4*a['beat'])].append(('hold',a['lane']))
                tails.add(round(4*b['beat']))
        if not groups:continue
        for tick in tails:
            totals['tails']+=1
            totals['transfer']+=any(k=='hold' for k,l in groups.get(tick,[]))
        for tick,chord in groups.items():
            if len(chord)==2:
                totals['chords']+=1
                totals['split']+=sorted(k for k,_ in chord)==['swipe','tap']
            chain=[groups.get(tick+j,[]) for j in range(4)]
            if all(len(g)==1 and g[0][0]=='tap' for g in chain):
                a,b,c,d=[g[0][1] for g in chain]
                if (a-b)*(c-b)>0 and (b-a)*(d-a)>0:
                    totals['runs']+=1
                    totals['pivot']+=(a==c)!=(b==d)
                    totals['parallel']+=(a-c)*(b-d)>0
        for tick in range(min(groups)+16,max(groups)-3):
            gap=1 if tick%2 else 2
            if gap==1:
                if not all(tick+j in groups for j in (-1,1)):continue
                label='pickup'
                y=int(tick in groups)
            else:
                if tick not in groups or tick-1 in groups or tick+1 in groups:continue
                label='accent'
                y=int(len(groups[tick])==2)
            phase=tick%16
            x=[1,t==1,t==2,diff=='SPECIAL',(item['bpm']-160)/60,
               phase<2,phase>=12,phase%4<=1,phase in (7,8,9,15),
               *[tick+j in groups for j in (-4,-3,-2,2,3,4,-16,-32,-8,8)],
               sum(tick-j in groups for j in range(5,17))/8]
            examples[label].append((item['id'],x,y))
    result={}
    for name,rows in examples.items():
        ids,x,y=zip(*rows)
        x=np.array(x,float);y=np.array(y,float)[:,None]
        pred=np.zeros_like(y);baseline=np.zeros_like(y)
        for fold in range(5):
            test=np.array(ids)%5==fold
            for target,columns in [(baseline,5),(pred,x.shape[1])]:
                w=fit(x[~test,:columns],y[~test])
                target[test]=1/(1+np.exp(-x[test,:columns]@w))
        result[name]=fit(x,y)[:,0].round(5).tolist()
        print(name,len(rows),'examples in',len(set(ids)),'songs, holdout log loss',
              float(loss(y,baseline)[0]),float(loss(y,pred)[0]))
    for key,tally in sorted(styles.items()):
        rates={k:round((tally[k]+1)/(tally[base]+2),4) for k,base in
               [('transfer','tails'),('split','chords'),('pivot','runs'),('parallel','runs')]}
        result[key]=rates
        print('phrases',key,rates)
    return result


def trajectory_priors():
    """Pool anonymous motion features, counting only playable checkpoints.

    The three duration bands are <=1, <=2 and >2 beats. Long straight
    sections and actual reversals must be distinguishable from hidden easing.
    """
    groups=defaultdict(list)
    motion=defaultdict(lambda: [Counter() for _ in range(3)])
    for entry in json.loads((DATA/'manifest.json').read_text('utf8'))['charts']:
        diff=entry['difficulty'].upper()
        level=entry['level']
        if diff not in ('EXPERT','SPECIAL') or level>30:
            continue
        tier='low' if level<27 else 'mid' if level<=28 else 'high'
        events=json.loads((DATA/entry['file']).read_text('utf8'))
        speeds=sorted((p['beat'],p['bpm']) for p in events if p['type']=='BPM')
        paths=[[p for p in e.get('connections',[e]) if not p.get('hidden')]
               for e in events if e['type'] in ('Single','Directional','Long','Slide')]
        points=[p['beat'] for c in paths for p in c]
        starts=Counter(round(c[0]['beat']*4) for c in paths)
        start,end=min(points),max(points)
        seconds=sum(max(0,min(end,v)-max(start,u))*60/bpm
                    for (u,bpm),(v,_) in zip(speeds,speeds[1:]+[(end,0)]))
        holds=[c for c in paths if len(c)>=2]
        if not holds or seconds<=0:continue
        groups[diff+tier].append([len(points)/seconds,
            sum(starts[round(c[0]['beat']*4)]>1 for c in holds)/len(holds),
            sum(round(c[-1]['beat']*4) in starts for c in holds)/len(holds),
            sum(n>1 for n in starts.values())/len(starts)])
        for c in holds:
            span=c[-1]['beat']-c[0]['beat']
            counts=motion[diff][int(span>1.01)+int(span>2.01)]
            steps=np.diff([p['lane'] for p in c])
            change=steps[abs(steps)>.1]
            if not len(change):continue
            counts['bent']+=1
            counts['mixed']+=len(steps)!=len(change)
            counts['reverse']+=min(change)<0<max(change)
            counts['multi']+=len(steps)>2
            counts['stepped']+=len(steps)>1
            counts['wide']+=max(p['lane'] for p in c)-min(p['lane'] for p in c)>=2
    result={}
    for key,rows in sorted(groups.items()):
        fields=['nps','start','release','chord']
        result[key]=dict(zip(fields,np.median(rows,axis=0).round(4).tolist()))
        print(key,len(rows),result[key])
    for key,bins in motion.items():
        result[key]=[{k:round((b[k]+1)/(b['bent']+2),4)
                      for k in ('mixed','reverse','multi','stepped','wide')} for b in bins]
        print(key,'motion',result[key])
    return result

def context(t, before, after, count, level, bpm):
    # Relative score among non-rapid attacks. Keep this order in both runtimes.
    return [1, t%16==0, t%4==0, t%2==1, before<2, before>=4, before>4,
            after<2, after>=4, after>4, min(count,12)/8, (bpm-150)/60,
            level==0, level==1, level==2, level==4]

def load():
    rows = []
    pool = [Counter() for _ in DIFF]
    for a in json.loads((DATA/'manifest.json').read_text('utf-8'))['charts']:
        if a['level'] > 30:  # special event challenge charts outside offered tiers
            continue
        level = DIFF.index(a['difficulty'])
        stats = pool[level]
        stats['charts'] += 1
        song = json.loads((DATA/a['file']).read_text('utf-8'))
        buckets = defaultdict(list)
        for e in song:
            if e['type'] in ('Single','Directional'):
                buckets[round(e['beat']*4)].append('D' if e['type']=='Directional' else 'F' if e.get('flick') else 'T')
            if e['type'] not in ('Long','Slide'):
                continue
            c = [p for p in e['connections'] if not p.get('hidden')]
            if len(c)<2: continue
            x, y = c[0], c[-1]
            t = round(x['beat']*4)
            duration = 4*(y['beat']-x['beat'])
            if duration<=0:continue
            buckets[t].append('H')
            stats['holds']+=1
            stats['beats']+=duration/4
            ticks=min(LENGTHS,key=lambda v:abs(v-duration))
            stats[ticks]+=1
            bend = max(z['lane'] for z in c)-min(z['lane'] for z in c)>.25
            stats['bend']+=bend
            stats['turn']+=len(c)>2 and bend
            stats['tail']+=bool(y.get('flick'))
            stats['hidden']+=len(c)!=len(e['connections'])
            stats['tailBeat']+=abs(y['beat']-round(y['beat']))<.05
            stats['evenTail']+=abs(2*y['beat']-round(2*y['beat']))<.07
        ts=sorted(buckets)
        perbar=Counter(t//16 for t in ts)
        for i,t in enumerate(ts):
            kinds=buckets[t]
            before=t-ts[i-1] if i else 16
            after=ts[i+1]-t if i+1<len(ts) else 16
            count=perbar[t//16]
            swipe=sum(k in 'FD' for k in kinds)
            pair=swipe==2
            stats['pairs']+=pair
            stats['arrows']+=kinds.count('D')==2
            stats['pink']+=kinds.count('F')==2
            stats['chords']+=len(kinds)==2
            stats['heads']+=len(kinds)
            stats['swipes']+=swipe
            stats['groups']+=1
            stats['pairedPause']+=pair and after>=4
            stats['pairedOn']+=pair and t%4==0
            rows.append((a['id'],level,context(t,before,after,count,level,a['bpm']),
                         ['H' in kinds,swipe>0,pair,len(kinds)>1]))
    return rows,pool

def fit(x,y):
    # L2 regularised multi-output logistic regression by Newton steps.
    w=np.zeros((x.shape[1],y.shape[1]))
    penalty=np.eye(len(w))*6
    penalty[0,0]=0.001
    for _ in range(15):
        p=1/(1+np.exp(-np.clip(x@w,-30,30)))
        grad=x.T@(p-y)+penalty@w
        delta=np.zeros_like(w)
        for k in range(w.shape[1]):
            scale=p[:,k]*(1-p[:,k])
            delta[:,k]=np.linalg.solve(x.T@(scale[:,None]*x)+penalty,grad[:,k])
        w-=delta
        if abs(delta).max()<1e-6: break
    return w

def loss(y,p):
    p=np.clip(p,1e-7,1-1e-7)
    return -(y*np.log(p)+(1-y)*np.log(1-p)).mean(axis=0)

def train():
    rows,pool=load()
    ids,levels,features,labels=zip(*rows)
    x=np.array(features,float)
    y=np.array(labels,float)
    print(len(set(ids)),'songs',len(ids),'groups')
    predictions=np.zeros_like(y)
    baseline=np.zeros_like(y)
    for fold in range(5):
        test=np.array(ids)%5==fold
        w=fit(x[~test],y[~test])
        predictions[test]=1/(1+np.exp(-x[test]@w))
        for i in range(5):
            mask=np.array(levels)==i
            baseline[test&mask]=y[(~test)&mask].mean(axis=0)
    print('log-loss',CLASSES)
    print('by difficulty',loss(y,baseline))
    print('with context ',loss(y,predictions))
    w=fit(x,y)
    packed={'weights':dict(zip(CLASSES,w.T.round(5).tolist())), 'style':{}}
    for name,c in zip(DIFF,pool):
        print(name,dict(c))
        h=max(1,c['holds'])
        style=dict(holdRate=h/c['groups'],bend=c['bend']/h, turn=c['turn']/max(1,c['bend']),
                   tail=c['tail']/h, pair=c['pairs']/c['groups'], side=c['arrows']/max(1,c['pairs']))
        packed['style'][name.upper()]={k:round(v,5) for k,v in style.items()}
        packed['style'][name.upper()]['length']=[round((c[t]+2)/(h+2*len(LENGTHS)),5) for t in LENGTHS]
    packed['motion']=trajectory_priors()
    packed['phrase']=phrase_priors()
    packed['voices']=arrangement_priors()
    serialized=json.dumps(packed,ensure_ascii=True,separators=(',',':'))
    (ROOT/'studio'/'gesture_weights.py').write_text('# Generated by scripts/train_gestures.py\nMODEL = '+serialized+'\n',encoding='utf-8')
    dist=ROOT/'website'
    (dist/'weights.js').write_text('// Generated from pooled gesture statistics.\nexport const gestureModel='+serialized+'\n',encoding='utf-8')

if __name__=='__main__': train()
