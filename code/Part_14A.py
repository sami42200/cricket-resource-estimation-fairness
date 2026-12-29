# PART 14A - one cell. Rolling-origin H4 and Part 13D diagnostic. No raw downloads or H0-H3 training.
from pathlib import Path
import io, zipfile, tempfile, hashlib, json
import pandas as pd
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_flow, breadth_first_order
from scipy.stats import t

base=Path('/kaggle/working')
roots=[base,Path('/kaggle/input')]
out=Path(tempfile.mkdtemp(prefix='Part14A_',dir=base))
def paths(pattern):
    return [p for root in roots for p in root.rglob(pattern) if p.is_file()]

def get(name):
    p=base/name
    if p.exists(): return p
    return next(iter(paths(name)),None)
def sha(b): return hashlib.sha256(b).hexdigest()
def csv_in(z,n): return pd.read_csv(z.open(n),dtype={'match_id':str})
z=zipfile.ZipFile(get('Part13A_fr6qf44n.zip'))
raw=z.read('locked_model.json')
assert sha(raw)=='a08419c99fec78c619423b8271499c91a00ca1895c79af46fb4639043fe6593e'
lock=json.loads(raw)
f=base/'DLS_PAPER_2/processed/chase_checkpoints.parquet'
data=(f if f.exists() else get('chase_checkpoints.parquet')).read_bytes()
assert sha(data)==lock['history_sha256']
hist=pd.read_parquet(io.BytesIO(data))
hist=hist[hist['format']=='T20'].copy()
stops=[5,8,10,12,15,18]
# ICC Standard table in tenths, indexed by overs completed then wickets lost.
K=566
ref=K-np.array([
[452,441,426,405,376,335,278,202,118,47],
[376,368,358,343,323,294,251,190,116,47],
[321,316,308,298,283,261,228,179,114,47],
[264,260,255,248,238,223,199,162,109,47],
[172,170,168,165,161,154,143,125,94,46],
[72,71,71,70,70,68,66,62,55,37]])
def loss(x,grid):
    par=x.first_innings_total.to_numpy(int)*grid.ravel()[x.cell.to_numpy(int)]//K
    decision=.5+.5*np.sign(x.current_runs.to_numpy()-par)
    return par,decision,100*np.abs(decision-x.actual_result.to_numpy())
def risk(x,grid):
    return float(x.weight.to_numpy()@loss(x,grid)[2])
distance=100*np.abs(np.arange(K+1)-ref.reshape(-1,1))/(60*K)
def solve(unary):
    # Source side of node (cell,k) means fitted par fraction >= k/566.
    ids=np.arange(unary.shape[0]*K).reshape(6,10,K)
    src=ids.size
    sink=src+1
    delta=np.diff(np.rint(unary*1e6).astype(np.int64),axis=1).ravel()
    big=int(np.abs(delta).sum())+1
    assert big<2**31
    neg=np.flatnonzero(delta<0)
    pos=np.flatnonzero(delta>0)
    u=[np.full(len(neg),src),pos]
    v=[neg,np.full(len(pos),sink)]
    cap=[-delta[neg],delta[pos]]
    for a,b in [(ids[:,:,1:],ids[:,:,:-1]),(ids[:-1],ids[1:]),(ids[:,:-1],ids[:,1:])]:
        u.append(a.ravel());v.append(b.ravel());cap.append(np.full(a.size,big))
    graph=csr_matrix((np.concatenate(cap),(np.concatenate(u),np.concatenate(v))),shape=(sink+1,sink+1))
    flow=maximum_flow(graph,src,sink)
    residual=graph-flow.flow
    residual.eliminate_zeros()
    side=np.zeros(sink+1,bool)
    side[breadth_first_order(residual,src,directed=True,return_predecessors=False)]=True
    grid=side[ids].sum(axis=2)
    assert not side[sink] and (np.diff(grid,axis=0)>=0).all() and (np.diff(grid,axis=1)>=0).all()
    assert np.array_equal(side[ids],np.arange(1,K+1)<=grid[:,:,None])
    check=np.rint(unary*1e6).astype(np.int64)
    assert check[np.arange(60),grid.ravel()].sum()==check[:,0].sum()+delta[neg].sum()+flow.flow_value
    return grid

def tidy(x):
    x=x.copy().reset_index(drop=True)
    x['match_id']=x.match_id.astype(str).str.replace(r'\.0$','',regex=True)
    x['date']=pd.to_datetime(x.date,utc=True).dt.tz_localize(None)
    x['cell']=10*x.checkpoint_over.map(dict(zip(stops,range(6))))+x.wickets_lost
    assert not x.duplicated(['match_id','checkpoint_over']).any()
    assert x.cell.notna().all() and x.wickets_lost.between(0,9).all()
    assert x.actual_result.isin([0,.5,1]).all()
    assert x.gender.isin(['female','male']).all()
    assert x.groupby('match_id')[['date','gender','actual_result']].nunique().eq(1).all().all()
    return x
def weighted(x):
    x=x.copy()
    x['weight']=.5/x.groupby('gender').match_id.transform('nunique')/x.groupby('match_id').match_id.transform('size')
    assert np.isclose(x.weight.sum(),1)
    return x
hist=tidy(hist)
later=tidy(csv_in(z,'later_states.csv'))
assert not set(hist.match_id)&set(later.match_id)
assert hist.date.max()<later.date.min()
x=tidy(pd.concat([hist,later],ignore_index=True))
assert x.match_id.nunique()==5080 and len(x)==26372
x['yr']=x.date.dt.year
print('Coverage',x.date.min(),x.date.max())
# Secondary sensitivity check on the sparse Part 13D result. No refitting.
dfile=get('Part13D_controls.zip')
if dfile:
    with zipfile.ZipFile(dfile) as zd:
        assert sha(zd.read('models.json'))=='a6982a6c516b30f8360e9b2714067a2ca11783c622ef4fc2a3ff173f20074fcd'
        k=['match_id','checkpoint_over','gender','actual_result','wickets_lost']
        q=weighted(later[k+['batting_first','batting_second']].merge(csv_in(zd,'later.csv'),on=k,validate='1:1'))
        assert len(q)==3810
        q['d']=q.Squared_loss-q.H4_loss
        changed=q.Squared_dec!=q.H4_dec
        assert changed.sum()==31 and abs(q.weight@q.d-.218645)<.00001
        q.loc[changed].to_csv(out/'squared_switches.csv',index=False)
        m=q.groupby('match_id').agg(g=('gender','first'),a=('batting_first','first'),b=('batting_second','first'),d=('d','mean'))
        def balanced(v):return v.groupby('g').d.mean().mean()
        loo=[dict(country=c,estimate=balanced(m[(m.a!=c)&(m.b!=c)])) for c in sorted(set(m.a)|set(m.b))]
        pd.DataFrame(loo).to_csv(out/'squared_country.csv',index=False)
        rev=100*((q.Squared_loss==100).astype(int)-(q.H4_loss==100).astype(int))
        tie=100*((q.Squared_loss==50).astype(int)-(q.H4_loss==50).astype(int))
        print('Squared minus H4: affected matches',q[changed].match_id.nunique(),'net worse/better matches',(m.d>0).sum(),(m.d<0).sum())
        print('Country omission range',pd.DataFrame(loo).estimate.agg(['min','max']).to_dict())
        print('Evaluation tie cost 0,25,50,100:',[round(q.weight@(rev+c*tie),5) for c in [0,.25,.5,1]])
else: print('Optional 13D archive missing; continuing rolling analysis.')
# Predefined annual folds. One year of validation; no refit on validation.
pred=[]; tuning=[]; frozen={}
for year in range(2022,2027):
    train=weighted(x[x.yr<year-1])
    val=weighted(x[x.yr==year-1])
    test=weighted(x[x.yr==year])
    assert train.date.max()<val.date.min() and val.date.max()<test.date.min()
    print('Year',year,'train/validation/test matches',*[d.match_id.nunique() for d in [train,val,test]],flush=True)
    if year==2024:
        assert set(train.match_id)==set(hist[hist.split=='train'].match_id)
        assert set(val.match_id)==set(hist[hist.split=='validation'].match_id)
        grid=np.array(lock['grid']); chosen=lock['selected_penalty']
        print('Reused locked Part 13A grid')
    else:
        cost=np.zeros((60,K+1))
        for j,g in train.groupby('cell'):
            par=g.first_innings_total.to_numpy(int)[:,None]*np.arange(K+1)//K
            dec=.5+.5*np.sign(g.current_runs.to_numpy()[:,None]-par)
            cost[int(j)]=g.weight.to_numpy()@(100*np.abs(dec-g.actual_result.to_numpy()[:,None]))
        fits=[]
        for lam in [.01,.03,.1,.3,1.,3.]:
            grid=solve(cost+lam*distance)
            score=risk(val,grid)
            shift=100*np.abs(grid-ref).mean()/K
            fits.append((round(score,10),shift,-lam,grid))
            tuning.append(dict(year=year,penalty=lam,validation=score,shift=shift))
            print('  penalty',lam,'validation',round(score,5),flush=True)
        _,_,minus,grid=min(fits,key=lambda f:f[:3])
        chosen=-minus
    frozen[year]=dict(penalty=chosen,grid=grid.tolist(),validation=risk(val,grid),validation_public=risk(val,ref))
    (out/'annual_models.json').write_text(json.dumps(frozen,indent=2))
    p,a,L=loss(test,ref)
    h,b,M=loss(test,grid)
    pred.append(test.assign(par_public=p,par_rolling=h,L=L,M=M,d=M-L,switch=a!=b,penalty=chosen))
    print('Selected',chosen,'test delta',round(test.weight@(M-L),6))
pd.DataFrame(tuning).to_csv(out/'new_tuning.csv',index=False)
r=pd.concat(pred,ignore_index=True)
r.to_csv(out/'predictions.csv',index=False)
def summarize(q,label,annual=False):
    m=q.groupby('match_id').agg(g=('gender','first'),yr=('yr','first'),a=('batting_first','first'),b=('batting_second','first'),L=('L','mean'),M=('M','mean'),d=('d','mean'),affected=('switch','max'))
    strata=m.groupby(['yr','g'] if annual else ['g'])
    w=1/(strata.ngroups*strata.d.transform('size'))
    est=w@m.d
    nodes={};pairs={}
    for a,b,u in zip(m.a,m.b,w*(m.d-strata.d.transform('mean'))):
        for c in (a,b):nodes[c]=nodes.get(c,0)+u
        k=tuple(sorted([a,b]));pairs[k]=pairs.get(k,0)+u
    v=sum(a*a for a in nodes.values())-sum(a*a for a in pairs.values())
    half=t.ppf(.975,len(nodes)-1)*np.sqrt(v) if v>1e-14 else np.nan
    effects=m.groupby('g').d.mean() if not annual else m.groupby(['yr','g']).d.mean().groupby(level=1).mean()
    return dict(period=label,n=len(m),public=w@m.L,H4=w@m.M,delta=est,low=est-half,high=est+half,
                women=effects['female'],men=effects['male'],affected=m.affected.sum(),switches=q.switch.sum())
report=pd.DataFrame([summarize(v,str(y)) for y,v in r.groupby('yr')]+[summarize(r,'pooled'),summarize(r,'equal_year',True)])
report.to_csv(out/'annual_results.csv',index=False)
print('Rolling H4 minus Public. Negative favours H4. Nominal dyadic intervals conditional on fitted rules.')
print(report.round(6).to_string(index=False))
print('Leave-one-year-out pooled estimates:',{int(y):round(summarize(r[r.yr!=y],'drop')['delta'],6) for y in sorted(r.yr.unique())})
archive=out.with_suffix('.zip')
with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as dest:
    for p in out.iterdir(): dest.write(p,p.name)
print(archive)
if 'get_ipython' in globals():
    from IPython.display import FileLink,display
    display(FileLink(str(archive)))
