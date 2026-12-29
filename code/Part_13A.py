# PART 13A - one cell. Fit H4 only. No raw downloads or H0-H3 training.
from pathlib import Path
import io, zipfile, tempfile, hashlib, json
import pandas as pd
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_flow, breadth_first_order
from scipy.stats import t

base=Path('/kaggle/working')
roots=[base,Path('/kaggle/input')]
out=Path(tempfile.mkdtemp(prefix='Part13A_',dir=base))
def paths(pattern):
    return [p for root in roots for p in root.rglob(pattern) if p.is_file()]
def history():
    name='chase_checkpoints.parquet'
    for p in paths(name):
        if p.name==name: return p.read_bytes(),str(p)
    for p in paths('*REPLICATION*zip'):
        with zipfile.ZipFile(p) as z:
            for n in z.namelist():
                if n.split('/')[-1]==name: return z.read(n),str(p)+'/'+n
    raise FileNotFoundError('Attach chase_checkpoints.parquet from Part 3 or the original REPLICATION_PAPER_2 ZIP. The later chases alone cannot train this historical model.')
raw,origin=history()
print('Training source',origin)
sha=lambda b:hashlib.sha256(b).hexdigest()
hist=pd.read_parquet(io.BytesIO(raw))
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
def prepare(df,expected):
    x=df.copy().reset_index(drop=True)
    x['match_id']=x.match_id.astype(str).str.replace(r'\.0$','',regex=True)
    x['date']=pd.to_datetime(x.date,utc=True).dt.tz_localize(None)
    assert not x.duplicated(['match_id','checkpoint_over']).any()
    assert x.gender.isin(['female','male']).all() and x.actual_result.isin([0,.5,1]).all()
    assert x.checkpoint_over.isin(stops).all() and x.wickets_lost.between(0,9).all()
    assert (x.current_runs<=x.first_innings_total).all()
    assert x.groupby('match_id')[['actual_result','gender','first_innings_total','date']].nunique().max().max()==1
    got=tuple(x.groupby('gender').match_id.nunique().reindex(['female','male']))+(len(x),)
    assert got==expected,(got,expected)
    x['cell']=x.checkpoint_over.map(dict(zip(stops,range(6))))*10+x.wickets_lost
    x['weight']=.5/x.groupby('gender').match_id.transform('nunique')/x.groupby('match_id').match_id.transform('size')
    assert np.isclose(x.weight.sum(),1)
    return x
train,val,test=[prepare(hist[hist.split==key],cnt) for key,cnt in
    [('train',(661,1395,11024)),('validation',(212,308,2582)),('test',(700,1041,8956))]]
assert train.date.max()<val.date.min() and val.date.max()<test.date.min()
assert hist.groupby('match_id').split.nunique().max()==1
print('Historical split dates',[(str(x.date.min().date()),str(x.date.max().date())) for x in [train,val,test]])
def loss(x,grid):
    par=x.first_innings_total.to_numpy(int)*grid.ravel()[x.cell.to_numpy(int)]//K
    decision=.5+.5*np.sign(x.current_runs.to_numpy()-par)
    return par,decision,100*np.abs(decision-x.actual_result.to_numpy())
def risk(x,grid):
    return float(x.weight.to_numpy()@loss(x,grid)[2])
# Exact integer-par training loss for every candidate threshold in each cell.
cost=np.zeros((60,K+1))
for j,x in train.groupby('cell'):
    par=x.first_innings_total.to_numpy(int)[:,None]*np.arange(K+1)//K
    decision=.5+.5*np.sign(x.current_runs.to_numpy()[:,None]-par)
    cost[int(j)]=x.weight.to_numpy()@(100*np.abs(decision-x.actual_result.to_numpy()[:,None]))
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
fits=[]; log=[]
for lam in [.01,.03,.1,.3,1.,3.]:
    grid=solve(cost+lam*distance)
    fits.append(grid)
    log.append(dict(penalty=lam,train=risk(train,grid),validation=risk(val,grid),
        mean_shift_pp=100*np.abs(grid-ref).mean()/K,changed_cells=int((grid!=ref).sum())))
choice=min(range(len(log)),key=lambda i:(round(log[i]['validation'],10),log[i]['mean_shift_pp'],-log[i]['penalty']))
grid=fits[choice]
print(pd.DataFrame(log).round(5).to_string(index=False))
print('Locked penalty',log[choice]['penalty'],'Public validation loss',round(risk(val,ref),5))
pd.DataFrame(log).to_csv(out/'tuning.csv',index=False)
pd.DataFrame(grid,index=stops,columns=range(10)).to_csv(out/'H4_par_numerators.csv',index_label='over')
meta=dict(history_sha256=sha(raw),selected_penalty=log[choice]['penalty'],denominator=K,
          grid=grid.tolist(),stops=stops,criterion='minimum 2023 match and competition balanced loss; no refit')
(out/'locked_model.json').write_text(json.dumps(meta,indent=2))
print('Model SHA256',sha((out/'locked_model.json').read_bytes()))
# Test only after locking. Both evaluation periods are retrospective.
sets={'historical':test}
files=paths('Part12A__w6n88ff.zip') or paths('Part12A*.zip')
if files:
    with zipfile.ZipFile(files[0]) as z:
        assert z.read('source.txt').strip()==b'Part 9C predictions'
        later=prepare(pd.read_csv(io.BytesIO(z.read('states.csv'))),(337,426,3810))
    assert test.date.max()<later.date.min()
    assert not set(hist.match_id.astype(str)) & set(later.match_id)
    assert np.array_equal(loss(later,ref)[0],later.Public_par.to_numpy())
    sets['later']=later
else:
    print('Part12A ZIP missing. Reporting historical test only.')
results=[]
for period,x in sets.items():
    pp,a,L=loss(x,ref)
    pq,b,M=loss(x,grid)
    x=x.assign(public=pp,H4=pq,public_loss=L,H4_loss=M,delta=M-L,changed=a!=b)
    x.to_csv(out/(period+'_states.csv'),index=False)
    m=x.groupby('match_id').agg(gender=('gender','first'),A=('batting_first','first'),B=('batting_second','first'),
        delta=('delta','mean'),affected=('changed','max'))
    for g in ['female','male','balanced']:
        z=m if g=='balanced' else m[m.gender==g]
        groups=z.groupby('gender').delta
        mu=groups.mean().mean()
        influence=(z.delta-groups.transform('mean'))/groups.transform('size')/groups.ngroups
        countries={};dyads={}
        for (i,r),u in zip(z.iterrows(),influence):
            for team in [r.A,r.B]: countries[team]=countries.get(team,0)+u
            pair=tuple(sorted([r.A,r.B]))
            dyads[pair]=dyads.get(pair,0)+u
        var=sum(v*v for v in countries.values())-sum(v*v for v in dyads.values())
        half=t.ppf(.975,len(countries)-1)*np.sqrt(var) if var>1e-14 else np.nan
        q=x if g=='balanced' else x[x.gender==g]
        avg=lambda v:np.average(v,weights=q.weight)
        harm=avg(q.delta.clip(lower=0))
        benefit=avg((-q.delta).clip(lower=0))
        assert np.isclose(harm-benefit,mu)
        results.append(dict(period=period,group=g,n=len(z),public=avg(q.public_loss),H4=avg(q.H4_loss),
            delta=mu,low=mu-half,high=mu+half,affected=z.affected.sum(),switches=q.changed.sum(),harm=harm,benefit=benefit))
report=pd.DataFrame(results)
report.to_csv(out/'results.csv',index=False)
print('H4 minus Public. Negative favours H4. Nominal country-dyadic intervals.')
print(report.round(5).to_string(index=False))
archive=out.with_suffix('.zip')
with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
    for f in out.iterdir(): z.write(f,f.name)
print(archive)
if 'get_ipython' in globals():
    from IPython.display import display,FileLink
    display(FileLink(str(archive)))
