"""Re-score sustainable attacks and existing chords using the shared learned priors."""
from bisect import bisect_left
from collections import Counter
from dataclasses import replace
from itertools import groupby
from math import exp

from scripts.two_finger_check import check_chart
from .gesture_weights import MODEL


def phrase_score(tick, marked, difficulty, tier, bpm, role):
    """Match the held-out song model's tick features. Tick zero is a downbeat."""
    phase=tick%16
    x=[1,tier=='mid',tier=='high',difficulty=='SPECIAL',(bpm-160)/60,
       phase<2,phase>=12,phase%4<=1,phase in (7,8,9,15),
       *[tick+j in marked for j in (-4,-3,-2,2,3,4,-16,-32,-8,8)],
       sum(tick-j in marked for j in range(5,17))/8]
    z=sum(a*b for a,b in zip(MODEL['phrase'][role],x,strict=True))
    return 1/(1+exp(-z))


def _context(t, before, after, count, difficulty, bpm, role):
    x = (1, t%16==0, t%4==0, bool(t%2), before<2, before>=4, before>4,
         after<2, after>=4, after>4, min(count,12)/8, (bpm-150)/60,
         difficulty=="EASY", difficulty=="NORMAL", difficulty=="HARD", difficulty=="SPECIAL")
    return sum(a*b for a,b in zip(MODEL['weights'][role], x))


def shape_voices(chart,track,tier,hand_report):
    """Shape an existing voiced hold or give its sustained answer to the other hand."""
    if not tier:return chart,hand_report
    import numpy as np
    beat=60000/chart.bpm
    gap=max(.251*beat,155)
    grid=lambda t:round((t-chart.offset_ms)*4/beat)
    notes=chart.sorted_notes()
    marked={grid(n.time_ms) for n in notes}
    by={round(c.beat*4):c for c in track.candidates}
    model=MODEL['voices']
    candidates=[]
    absorbed=set()
    bent=False
    changes=[]
    for i,n in enumerate(notes):
        if n.type!='long' or n.end_flick or not n.end_ms or n.hand not in (0,1):continue
        a,b=grid(n.time_ms),grid(n.end_ms)
        length=n.end_ms-n.time_ms
        if length<max(2*gap,beat-.1):continue
        home=4*n.hand
        # Use the backend's existing continuous pitch estimates, not the
        # quantised onset pitches. Do not turn vibrato into small zigzags.
        if track.pitch is not None and length>=810:
            ts=track.pitch.times*1000
            mask=(ts>=n.time_ms)&(ts<=n.end_ms)&np.isfinite(track.pitch.midi)
            t=ts[mask];f=track.pitch.midi[mask]
            if len(f)>12 and t[-1]-t[0]>.84*length and np.max(np.diff(t))<90:
                contour=np.array([np.median(f[max(j-2,0):j+3]) for j in range(len(f))])
                delta=contour-contour[0]
                peak=float(np.max(delta))
                if 1.18<=peak<=5.7 and np.min(delta)>-.62 and np.max(np.abs(np.diff(delta)))<.76:
                    top=np.flatnonzero(delta>=peak*.74)
                    if len(top)>3 and t[top[-1]]-t[top[0]]>=175 and t[top[0]]-t[0]>80:
                        k=a+round((t[top[0]]-n.time_ms)*4/beat)
                        at=chart.offset_ms+k*beat/4
                        if min(at-n.time_ms,n.end_ms-at)>=gap and not any(
                            1<abs(q.time_ms-at)<gap for q in notes):
                            last=home if delta[-1]<peak*.34 else home+1
                            path=[dict(time_ms=n.time_ms,lane=home),dict(time_ms=at,lane=home+1),
                                  dict(time_ms=n.end_ms,lane=last)]
                            notes[i]=replace(n,lane=home,end_lane=last,connections=path)
                            bent=True
                            continue
        if length>1430 or n.time_ms<1000 or n.end_ms>chart.duration_ms-300:continue
        c=by.get(a)
        if not c or c.sustain_beats<(.625 if c.pitch is not None else .85):continue
        phase=(a-chart.bar_start_mod*4)%16
        x=[1,tier=='mid',tier=='high',chart.difficulty=='SPECIAL',(chart.bpm-160)/60,
           phase==0,phase%4==0,phase>=8,b-a>=6,b-a>=8,b-a>=12,
           a-1 in marked,a-2 in marked,a-4 in marked,b+1 in marked,b+2 in marked,
           sum(a-j in marked for j in range(3,9))/6,sum(b+j in marked for j in range(3,9))/6]
        score=sum(k*v for k,v in zip(x,model['pair'],strict=True))
        candidates.append((score+.52*c.strength+.23*min(2,c.sustain_beats),i))
    limit=round(chart.duration_ms/beat/4*(.065+model[chart.difficulty+tier]['duets']))
    for _,i in sorted(candidates,reverse=True):
        if len(changes)>=limit:break
        n=notes[i];a=n.time_ms;b=n.end_ms
        if any(abs(a-u)<11*beat for u in changes):continue
        other=[j for j,q in enumerate(notes) if i!=j and q.time_ms<b+gap and (q.end_ms or q.time_ms)>a-gap]
        if any(notes[j].type!='tap' or notes[j].time_ms<a-.01 for j in other):continue
        pivot=a+round((b-a)/beat)*beat/2
        if min(pivot-a,b-pivot)<gap or len(other)>4:continue
        absorbed.update(other);changes.append(a)
        for h in (0,1):
            lane=1+4*h
            sign=1 if len(changes)%2==0 or not h else -1
            path=[dict(time_ms=a,lane=lane),dict(time_ms=pivot,lane=lane+sign),dict(time_ms=b,lane=lane)]
            changed=replace(n,hand=h,lane=lane,end_lane=lane,connections=path)
            if h==n.hand:notes[i]=changed
            else:notes.append(changed)
    if not changes and not bent:return chart,hand_report
    result=replace(chart,notes=sorted((n for i,n in enumerate(notes) if i not in absorbed),
                                     key=lambda n:(n.time_ms,n.lane)))
    report=check_chart(result.to_dict())
    if (report['clean_solvable'] and report['verdict']=='PASS' and not report['hard_count']
            and not report['avoid_plus_count'] and report['avoid_count']<=hand_report['avoid']):
        return result,dict(hand_report,avoid=report['avoid_count'],caution=report['caution_count'],
                           verdict=report['verdict'])
    return chart,hand_report


def phrase_weights(candidates, difficulty, bpm, down):
    """Use the hold-length prior only where the audio supports a sustained note."""
    prior=MODEL["style"][difficulty]["length"]
    ticks=[round((c.beat-down)*4) for c in candidates]
    pulses=sorted(set(t for t,c in zip(ticks,candidates) if c.strength>=.36))
    bars=Counter(t//16 for t in pulses)
    out=[]
    for t,c in zip(ticks,candidates):
        if c.sustain_beats<.5:
            out.append(c)
            continue
        i=bisect_left(pulses,t)
        j=i+int(i<len(pulses) and pulses[i]==t)
        left=t-pulses[i-1] if i else 16
        right=pulses[j]-t if j<len(pulses) else 16
        logit=_context(t,left,right,bars[t//16],difficulty,bpm,"green")
        duration=max(0,min(7,round(2*c.sustain_beats)-1))
        bias=.13*prior[duration]+.055*max(-1.5,min(1.5,logit+1.35))
        out.append(replace(c,strength=max(.005,float(c.strength)+bias)))
    return out


def shape_holds(chart, track, tier, hand_report):
    """Place audible corners on the held side, never through the free hand.

    The Python mapper has already chosen valid start and release times.
    Keep those times and skip checkpoints that would land on a rapid run.
    """
    if not tier:
        return chart,hand_report
    prior=MODEL['motion'][chart.difficulty]
    beat=60000/chart.bpm
    rapid=max(125.01,.251*beat)
    notes=chart.sorted_notes()
    ticks={round(c.beat*4):c for c in track.candidates}
    occupied=Counter()
    for n in notes:
        if n.type=='long':
            for pt in n.connections or [dict(time_ms=n.time_ms),dict(time_ms=n.end_ms)]:
                if not pt.get('hidden'):occupied[round(pt['time_ms'],1)]+=1
        else:occupied[round(n.time_ms,1)]+=1
    times=sorted(occupied)
    def point(t):
        return ticks.get(round(4*(t-chart.offset_ms)/beat))
    def feasible(t):
        i=bisect_left(times,t-rapid-.2)
        return all(abs(q-t)<.2 and occupied[q]==1 for q in times[i:i+4] if q<t+rapid+.2)
    plans=[]
    for i,n in enumerate(notes):
        if n.type!='long' or n.hand not in (0,1):continue
        span=(n.end_ms-n.time_ms)/beat
        if span<.99:continue
        nodes=[x for x in n.connections or [] if not x.get('hidden')]
        if len(nodes)>2:continue
        a=point(n.time_ms)
        spacing=beat/2
        options=[]
        for j in range(1,int(span*2+.01)):
            t=n.time_ms+j*spacing
            if min(t-n.time_ms,n.end_ms-t)<=rapid or not feasible(t):continue
            c=point(t)
            if not c:continue
            change=(c.pitch-a.pitch if a and c.pitch and a.pitch else 0)
            options.append((float(c.strength)+.09*min(5,abs(change)),t,change))
        if not options:continue
        info=prior[int(span>1.01)+int(span>2.01)]
        options.sort(reverse=True)
        plans.append((options[0][0]+info['stepped']+.14*min(4,span),i,options,info))
    scale={'low':.68,'mid':1.,'high':1.32}[tier]
    limit=round(sum((.22+q['stepped']*.53+q['mixed'])*scale for _,_,_,q in plans))
    if not limit:return chart,hand_report
    modified=0
    for _,i,options,info in sorted(plans,reverse=True):
        if modified>=limit:break
        n=notes[i]
        home=n.hand*4
        if not home<=n.lane<=home+2:continue
        _,t,change=options[0]
        direction=1 if change>0 else -1 if change<0 else (1 if n.hand else -1)
        if not home<=n.lane+direction<=home+2:direction=-direction
        start,other=n.lane,n.lane+direction
        cuts=[t]
        if len(options)>1 and tier!='low' and info['multi']>.24:
            cuts=sorted([t,options[1][1]])
        if len(cuts)==2:
            lanes=([start,start,other,start] if change else [start,other,other,start])
        elif change or modified%2:
            lanes=[start,other,other]
        else:
            lanes=[start,start,other]
        path=[dict(time_ms=n.time_ms,lane=start)]
        for at,lane in zip(cuts+[n.end_ms],lanes[1:]):
            prev=path[-1]
            if chart.difficulty=='SPECIAL' and lane!=prev['lane'] and at-prev['time_ms']>180:
                for u in (.25,.5,.75):
                    path.append(dict(time_ms=prev['time_ms']+(at-prev['time_ms'])*u,
                                     lane=prev['lane']+(lane-prev['lane'])*u*u*(3-2*u),hidden=True))
            path.append(dict(time_ms=at,lane=lane))
        if n.end_flick:path[-1]['flick']=True
        notes[i]=replace(n,end_lane=lanes[-1],connections=path)
        for cut in cuts:
            key=round(cut,1)
            if not occupied[key]:times.insert(bisect_left(times,key),key)
            occupied[key]+=1
        modified+=1
    result=replace(chart,notes=notes)
    report=check_chart(result.to_dict())
    if (report['clean_solvable'] and not report['hard_count'] and not report['avoid_plus_count']
        and report['avoid_count']<=hand_report['avoid'] and
        (report['verdict']=='PASS' or hand_report['verdict']!='PASS')):
        return result,dict(hand_report,avoid=report['avoid_count'],caution=report['caution_count'],
                           verdict=report['verdict'])
    return chart,hand_report


def pair_accents(chart, track, hand_report, tier=None):
    """Convert widely spaced, two-hand accents in place, never create another chord."""
    style=MODEL['style'][chart.difficulty]
    groups=[list(g) for _,g in groupby(chart.sorted_notes(),lambda n:round(n.time_ms,2))]
    limit=round(len(groups)*style['pair'])
    if not limit:
        return chart,hand_report
    beat=60000/chart.bpm
    times=[g[0].time_ms for g in groups]
    ticks=[round(4*((t-chart.offset_ms)/beat-chart.bar_start_mod)) for t in times]
    marked=set(ticks)
    bars=Counter(t//16 for t in ticks)
    candidates={round(c.beat*4):c for c in track.candidates}
    choices=[]
    locked_until=-1e5
    for i,(t,g) in enumerate(zip(times,groups)):
        previous=locked_until
        locked_until=max(locked_until,*[float(n.end_ms or -1e5) for n in g])
        if len(g)!=2 or not all(n.type in ('tap','flick','slide') for n in g):continue
        if t-previous<max(176,.5*beat) or not 650<t<chart.duration_ms-200:continue
        if not (g[0].lane<=2 and g[1].lane>=4 and g[1].lane-g[0].lane>=3):continue
        before=t-times[i-1] if i else 1e5
        after=times[i+1]-t if i+1<len(groups) else 1e5
        if before<max(148,beat*.48) or after<max(182,beat*.48):continue
        if i+1<len(groups) and after<beat*.76 and any(n.type!='tap' for n in groups[i+1]):continue
        if i and before<beat*.76 and any(n.type in ('flick','slide') for n in groups[i-1]):continue
        c=candidates.get(round(4*(t-chart.offset_ms)/beat))
        if c is None or c.strength<.25:continue
        z=_context(ticks[i],round(4*before/beat),round(4*after/beat),bars[ticks[i]//16],
                   chart.difficulty,chart.bpm,'pair')
        accent=phrase_score(ticks[i],marked,chart.difficulty,tier,chart.bpm,'accent') if tier else 0.
        choices.append((z+1.8*float(c.strength)+float(c.centroid)+accent,i))
    chosen=[]
    for _,i in sorted(choices,reverse=True):
        if len(chosen)>=limit:break
        if all(abs(times[i]-times[j])>=max(1950,6*beat) for j in chosen):
            chosen.append(i)
    if not chosen:return chart,hand_report
    arrows=round(len(chosen)*style['side'])
    for rank,i in enumerate(chosen):
        use_arrows=rank<arrows
        groups[i]=[replace(n,hand=h,lane=(1,5)[h],type='slide' if use_arrows else 'flick',
                           direction=('left','right')[h] if use_arrows else 'up')
                   for h,n in enumerate(groups[i])]
    result=replace(chart,notes=[n for g in groups for n in g])
    report=check_chart(result.to_dict())
    if (report['clean_solvable'] and not report['hard_count'] and not report['avoid_plus_count']
        and report['avoid_count']<=hand_report['avoid'] and
        (report['verdict']=='PASS' or hand_report['verdict']!='PASS')):
        return result,dict(hand_report,avoid=report['avoid_count'],caution=report['caution_count'],
                           verdict=report['verdict'])
    return chart,hand_report
