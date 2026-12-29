# PART 12C | One cell. Uses the original Part 12A states.
from pathlib import Path
import csv, io, zipfile, itertools, math
from statistics import NormalDist
import numpy as np

base=Path('/kaggle/working')
name='Part12A__w6n88ff.zip'
src=base/name
if not src.exists():
    src=next(Path('/kaggle/input').rglob(name),None)
if not src:
    raise FileNotFoundError('Attach the original Part12A__w6n88ff.zip as input.')
with zipfile.ZipFile(src) as z:
    assert z.read('source.txt').strip()==b'Part 9C predictions'
    rows=list(csv.DictReader(io.StringIO(z.read('states.csv').decode('utf-8-sig'))))
def col(key):
    return np.array([float(r[key]) for r in rows])
keys=[(r['gender'],r['match_id']) for r in rows]
ids=sorted(set(keys))
index={k:i for i,k in enumerate(ids)}
idx=np.array([index[k] for k in keys])
J=np.bincount(idx)
female=np.array([k[0]=='female' for k in ids])
o,w,s,S,y=map(col,['checkpoint_over','wickets_lost','current_runs','first_innings_total','actual_result'])
p=col('Public_par')
assert len(rows)==3810 and len(ids)==763 and female.sum()==337
assert len(set(zip(keys,o)))==len(rows)
assert set(o)=={5,8,10,12,15,18} and np.all(S>=s)
team={}
for k,r in zip(keys,rows):
    pair=tuple(sorted([r['batting_first'].strip(),r['batting_second'].strip()]))
    assert team.setdefault(k,pair)==pair and pair[0]!=pair[1]
pairs=[team[k] for k in ids]
countries=sorted(set(itertools.chain.from_iterable(pairs)))
B=np.array([[a in pair for pair in pairs] for a in countries],float)
D=np.array([[a==pair for pair in pairs] for a in sorted(set(pairs))],float)
def match(v):
    return np.bincount(idx,weights=v,minlength=len(ids))/J
def decision(par):
    return .5+.5*np.sign(s-par)
allrows=np.ones(len(rows),bool)
level=np.where(female[idx],120.59269662921348,152.45816186556928)
# Required scoring rate above initial rate, evaluated without division
pressure=20*s<o*(S+1)
tests=[
    ('4+ wickets lost vs 0-1',w>=4,w<=1),
    ('First total above vs at/below training mean',S>level,S<=level),
    ('Required rate above vs at/below initial rate',pressure,~pressure)]
groups={'women':female.astype(float)/337,'men':(~female).astype(float)/426}
groups['balanced']=(groups['women']+groups['men'])/2
summary=[]; contrasts=[]; switched=[]
for model,expected in [('H2',1.99478),('H1',1.9580)]:
    q=col(model+'_par')
    a,b=decision(p),decision(q)
    d=100*(abs(b-y)-abs(a-y))
    ch=a!=b
    assert np.all(d[~ch]==0)
    assert abs(groups['balanced']@match(d)-expected)<.00002
    print(model,'changed stops',ch.sum(),'affected matches',len(set(idx[ch])))
    for i in np.flatnonzero(ch):
        switched.append(dict(model=model,match_id=keys[i][1],gender=keys[i][0],
            over=o[i],wickets=w[i],first_total=S[i],score=s[i],public_par=p[i],
            fitted_par=q[i],par_shift=q[i]-p[i],required_rate=(S[i]+1-s[i])/(20-o[i]),
            result=y[i],public_decision=a[i],fitted_decision=b[i],loss_change=d[i],
            balanced_contribution=groups['balanced'][idx[i]]*d[i]/J[idx[i]]))
    masks=[('all',allrows),('lower par',q<p),('higher par',q>p),('same par',q==p),
           ('0-1 wickets',w<=1),('2-3 wickets',(w>=2)&(w<=3)),('4+ wickets',w>=4),
           ('higher total',S>level),('lower total',S<=level),
           ('rate up',pressure),('rate flat/down',~pressure)]
    masks += [(f'over {k}',o==k) for k in [5,8,10,12,15,18]]
    for label,mask in masks:
        for g,weights in groups.items():
            wt=weights[idx]/J[idx]
            selected=mask & (wt>0)
            mass=wt@mask
            if mass==0: continue
            moved=selected & ch
            freq=wt@moved
            harm=wt@(mask*np.maximum(d,0))
            benefit=wt@(mask*np.maximum(-d,0))
            net=harm-benefit
            summary.append(dict(model=model,group=g,state=label,stops=selected.sum(),
                matches=len(set(idx[selected])),changed=moved.sum(),affected=len(set(idx[moved])),
                share_pct=100*mass,switch_pct=100*freq/mass,
                loss_given_switch=net/freq if freq else np.nan,
                harm_pp=harm,benefit_pp=benefit,contribution_pp=net,within_state_pp=net/mass))
    # Conditional loss differences, retaining original within-match weights.
    # Each competition gets 50% after conditioning.
    def conditional(mask):
        mass=match(mask.astype(float))
        loss=match(mask*d)
        point=0.
        influence=np.zeros(len(ids))
        for g in ['women','men']:
            wt=groups[g]
            denom=wt@mass
            if denom==0: return np.nan,np.full(len(ids),np.nan)
            mu=(wt@loss)/denom
            point+=.5*mu
            influence+=.5*wt*(loss-mu*mass)/denom
        return point,influence
    for label,left,right in tests:
        u,iu=conditional(left)
        v,iv=conditional(right)
        z=iu-iv
        var=((B@z)**2).sum()-((D@z)**2).sum()
        se=math.sqrt(var) if var>1e-14 else np.nan
        est=u-v
        contrasts.append(dict(model=model,contrast=label,estimate=est,se=se,
            p=math.erfc(abs(est/se)/math.sqrt(2)) if np.isfinite(se) else np.nan))
    print('Balanced results: state | switches | harm | benefit | net contribution (pp)')
    for r in summary:
        if r['model']==model and r['group']=='balanced':
            print(r['state'],r['changed'],*(round(r[k],4) for k in ['harm_pp','benefit_pp','contribution_pp']))
# Six exploratory contrasts. Normal approximation with dyadic covariance.
M=len(contrasts)
crit=NormalDist().inv_cdf(1-.05/(2*M))
running=0
for j,r in enumerate(sorted(contrasts,key=lambda r:r['p'] if np.isfinite(r['p']) else 1)):
    running=max(running,min(1,(M-j)*r['p'])) if np.isfinite(r['p']) else running
    r['holm_p']=running if np.isfinite(r['p']) else np.nan
    r['simultaneous_low']=r['estimate']-crit*r['se']
    r['simultaneous_high']=r['estimate']+crit*r['se']
    print(r['model'],r['contrast'],f"{r['estimate']:+.3f} [{r['simultaneous_low']:+.3f},{r['simultaneous_high']:+.3f}] Holm p={r['holm_p']:.5f}")
path=base/'Part12C_mechanisms.zip'
with zipfile.ZipFile(path,'w',zipfile.ZIP_DEFLATED) as z:
    for filename,data in [('states',summary),('contrasts',contrasts),('switches',switched)]:
        stream=io.StringIO()
        writer=csv.DictWriter(stream,fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)
        z.writestr(filename+'.csv',stream.getvalue())
print(path)
if 'get_ipython' in globals():
    from IPython.display import display,FileLink
    display(FileLink(str(path)))
