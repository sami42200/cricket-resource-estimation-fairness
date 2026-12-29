# Part 12B | Paired timing and selection analysis. Run as ONE cell.
from pathlib import Path
from collections import defaultdict
import numpy as np, csv, io, zipfile, hashlib, itertools, tempfile
from scipy.stats import t

base=Path('/kaggle/working')
roots=[base,Path('/kaggle/input')]
out=Path(tempfile.mkdtemp(prefix='Part12B_',dir=base))
def load():
    wanted='Part12A__w6n88ff.zip'
    files=[p for root in roots for p in root.rglob('Part12A*.zip')]
    for p in sorted(files,key=lambda p:(p.name!=wanted,-p.stat().st_mtime)):
        with zipfile.ZipFile(p) as z:
            if 'states.csv' in z.namelist() and z.read('source.txt').strip()==b'Part 9C predictions':
                data=z.read('states.csv')
                print('Source',p)
                (out/'source.txt').write_text(str(p)+'\nstates.csv SHA256 '+hashlib.sha256(data).hexdigest())
                return list(csv.DictReader(io.StringIO(data.decode('utf-8-sig'))))
    for root in roots:
        for p in root.rglob('independent_scored_decisions.parquet'):
            import pandas as pd
            df=pd.read_parquet(p)
            print('Source',p)
            (out/'source.txt').write_text(str(p))
            return df[df['format']=='T20'].to_dict('records')
    raise FileNotFoundError('Attach Part12A__w6n88ff.zip as a Kaggle input. No previous analysis needs rerunning.')
def save(name,rows):
    with (out/(name+'.csv')).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
pairs=[('Public','H2'),('Public','H1'),('H1','H2'),('Public','Proportional')]
labels=[b+' minus '+a for a,b in pairs]
groups=['female','male']
stops=[5,8,10,12,15,18]
matches=defaultdict(dict)
teams={}
cells=defaultdict(lambda:np.zeros(5))
for r in load():
    g=r['gender']
    key=(g,str(r['match_id']))
    names=tuple(sorted([str(r['batting_first']).strip(),str(r['batting_second']).strip()]))
    assert len(set(names))==2 and teams.setdefault(key,names)==names
    o,s,w=[int(float(r[k])) for k in ['checkpoint_over','current_runs','wickets_lost']]
    y=float(r['actual_result'])
    assert y in (0,.5,1) and o in stops and o not in matches[key]
    def decision(m):
        par=int(float(r[m+'_par']))
        return 1 if s>par else (.5 if s==par else 0)
    diff=np.array([100*(abs(decision(b)-y)-abs(decision(a)-y)) for a,b in pairs])
    change=np.array([decision(a)!=decision(b) for a,b in pairs])
    gap=s-int(float(r['Public_par']))
    matches[key][o]=(diff,change,w,gap)
keys=sorted(matches)
n=len(keys)
N=np.array([len(matches[k]) for k in keys])
G=np.array([k[0] for k in keys])
for g,expected in zip(groups,[(337,1698,291),(426,2112,361)]):
    idx=G==g
    assert (idx.sum(),N[idx].sum(),sum(12 in matches[k] for k in keys if k[0]==g))==expected
assert all(sorted(matches[k])==stops[:len(matches[k])] for k in keys)
X=np.full((n,6,4),np.nan)
C=np.zeros((n,6,4),bool)
for i,k in enumerate(keys):
    for j,o in enumerate(stops[:N[i]]):
        d,c,w,gap=matches[k][o]
        X[i,j]=d
        C[i,j]=c
        for m,label in enumerate(labels):
            band='0-1' if w<2 else ('2-3' if w<4 else '4+')
            near='within5' if abs(gap)<=5 else ('behind' if gap<0 else 'ahead')
            cells[k[0],label,o,band,near]+=np.array([1,int(c[m]),max(d[m],0)/N[i],max(-d[m],0)/N[i],1/N[i]])
A=np.nanmean(X,axis=1)
live=N>=4
assert np.allclose([A[G==g].mean(0) for g in groups],
  [[2.31701,2.04006,.27695,1.08309],[1.67254,1.87598,-.20344,-.07629]],atol=.00001,rtol=0)
assert np.array_equal([C[G==g].sum((0,1)) for g in groups],[[156,149,21,188],[154,172,40,205]])
print('Verified 763 T20 chases and 3810 stops. Positive values mean higher candidate loss.')
cellrows=[]
for (g,label,o,w,near),(count,changed,harm,gain,mass) in sorted(cells.items()):
    total=(G==g).sum()
    cellrows.append(dict(group=g,pair=label,over=o,wickets=w,public_gap=near,
        n=int(count),changed=int(changed),mass=mass/total,harm=harm/total,
        benefit=gain/total,contribution=(harm-gain)/total))
for g in groups:
    for m,label in enumerate(labels):
        assert np.isclose(sum(r['contribution'] for r in cellrows if r['group']==g and r['pair']==label),A[G==g,m].mean())
save('wicket_stage_contributions',cellrows)
# Each row is a match. Contrast definitions preserve pairing for nested cohorts.
S=np.where(live[:,None],A,np.nan)
F=np.where(live[:,None],X[:,0],np.nan)
Y=X[:,3]
values={'all':A,'survivors_all':S,'ended_before_12':np.where(live[:,None],np.nan,A),
        'survivors_5':F,'paired_12_minus_5':Y-F,'within_12_minus_average':Y-S}
values.update({f'over_{o}':X[:,j] for j,o in enumerate(stops)})
nodes=sorted(set(itertools.chain.from_iterable(teams.values())))
def design(ids):
    levels={v:i for i,v in enumerate(sorted(set(ids)))}
    return np.eye(len(levels))[list(map(levels.get,ids))].T
D=design([teams[k] for k in keys])
B=np.array([[float(country in teams[k]) for k in keys] for country in nodes])
# Country-dyadic sandwich: sum country score squares minus country-pair score squares.
def estimate(g,drop=None):
    mask=G==g
    if drop is not None: mask &= B[drop]==0
    mu={}; influence={}
    for name,x in values.items():
        ok=mask & np.isfinite(x[:,0])
        assert ok.sum()>0
        mu[name]=x[ok].mean(0)
        influence[name]=np.where(ok[:,None],(x-mu[name])/ok.sum(),0)
    for obj in [mu,influence]:
        obj['selection_all']=obj['survivors_all']-obj['all']
        obj['selection_5']=obj['survivors_5']-obj['over_5']
        obj['total_12_minus_all']=obj['over_12']-obj['all']
        assert np.allclose(obj['selection_all']+obj['within_12_minus_average'],obj['total_12_minus_all'])
    return mu,influence
def combine(f,m):
    return {'female':f,'male':m,
            'balanced':{k:(f[k]+m[k])/2 for k in f},
            'female_minus_male':{k:f[k]-m[k] for k in f}}
f,fi=estimate('female')
m,mi=estimate('male')
point=combine(f,m)
inf=combine(fi,mi)
leave=[]
for j,country in enumerate(nodes):
    alt=combine(estimate('female',j)[0],estimate('male',j)[0])
    for g in point:
        for k in ['all','paired_12_minus_5','selection_all','within_12_minus_average']:
            for i,label in enumerate(labels):
                leave.append(dict(group=g,metric=k,pair=label,excluded=country,
                    estimate=alt[g][k][i],change=alt[g][k][i]-point[g][k][i]))
save('leave_one_country_out',leave)
results=[]
for g in point:
    for k,mu in point[g].items():
        z=inf[g][k]
        v=((B@z)**2).sum(0)-((D@z)**2).sum(0)
        relevant=[k] if k in values else {'selection_all':['all'],'selection_5':['over_5'],
                    'total_12_minus_all':['all']}[k]
        used=np.isfinite(values[relevant[0]][:,0])
        if g in groups: used &= G==g
        countries=int((B[:,used].sum(1)>0).sum())
        crit=t.ppf(.975,countries-1)
        for i,label in enumerate(labels):
            se=np.sqrt(v[i]) if v[i]>1e-14 else np.nan
            results.append(dict(group=g,pair=label,metric=k,n=int(used.sum()),countries=countries,
                estimate=mu[i],variance=v[i],se=se,low=mu[i]-crit*se,high=mu[i]+crit*se))
save('paired_country_intervals',results)
print('Nominal 95% dyadic intervals. NaN = unavailable. No multiplicity adjustment.')
for r in results:
    if r['metric'] in ['all','selection_all','within_12_minus_average','paired_12_minus_5']:
        if r['group']=='balanced' or r['pair']=='H2 minus Public' or (r['pair']=='H2 minus H1' and r['group']=='female_minus_male'):
            print(r['group'],r['pair'],r['metric'],f"{r['estimate']:+.4f} [{r['low']:+.4f},{r['high']:+.4f}]")
print('Balanced H2 minus Public, leave-one-country-out ranges')
for k in ['all','paired_12_minus_5']:
    q=[r for r in leave if r['group']=='balanced' and r['pair']==labels[0] and r['metric']==k]
    print(k,round(min(r['estimate'] for r in q),4),round(max(r['estimate'] for r in q),4),
          'largest change excluding',max(q,key=lambda r:abs(r['change']))['excluded'])
for g in groups:
    print(g,'largest H2 minus Public contributions, n>=20')
    q=[r for r in cellrows if r['pair']==labels[0] and r['group']==g and r['n']>=20]
    for r in sorted(q,key=lambda r:-abs(r['contribution']))[:4]:
        print(r['over'],r['wickets'],r['public_gap'],r['n'],r['changed'],round(r['contribution'],4))
archive=out.with_suffix('.zip')
with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
    for p in out.iterdir(): z.write(p,p.name)
print(archive)
if 'get_ipython' in globals():
    from IPython.display import display,FileLink
    display(FileLink(str(archive)))
