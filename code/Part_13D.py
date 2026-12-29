# Part 13D | two new fits. No re-selection, no H4 retraining.
import io, json, hashlib, zipfile
from pathlib import Path
import numpy as np, pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_flow,breadth_first_order
from scipy.stats import t

base=Path('/kaggle/working')
def locate(name):
    for root in (base,Path('/kaggle/input')):
        for p in root.rglob(name):
            if p.is_file(): return p
    raise FileNotFoundError(name)
sha=lambda x:hashlib.sha256(x).hexdigest()
arc=zipfile.ZipFile(locate('Part13A_fr6qf44n.zip'))
raw=arc.read('locked_model.json')
assert sha(raw)=='a08419c99fec78c619423b8271499c91a00ca1895c79af46fb4639043fe6593e'
lock=json.loads(raw)
data=locate('chase_checkpoints.parquet').read_bytes()
assert sha(data)==lock['history_sha256']
hist=pd.read_parquet(io.BytesIO(data))
train=hist[(hist['format']=='T20')&(hist.split=='train')].copy()
assert len(train)==11024 and train.match_id.nunique()==2056
assert pd.to_datetime(train.date).dt.year.max()<=2022
K=566
lam=lock['selected_penalty']
assert lam==.3 and lock['denominator']==K
stops=[5,8,10,12,15,18]
assert stops==lock['stops']
P=K-np.array([[452,441,426,405,376,335,278,202,118,47],
[376,368,358,343,323,294,251,190,116,47],
[321,316,308,298,283,261,228,179,114,47],
[264,260,255,248,238,223,199,162,109,47],
[172,170,168,165,161,154,143,125,94,46],
[72,71,71,70,70,68,66,62,55,37]])
H=np.array(lock['grid'])
def cells(x):
    return 10*x.checkpoint_over.map(dict(zip(stops,range(6))))+x.wickets_lost
train['cell']=cells(train)
train['wt']=.5/train.groupby('gender').match_id.transform('nunique')/train.groupby('match_id').match_id.transform('size')
assert np.isclose(train.wt.sum(),1)
C=np.zeros((2,60,K+1))
S=np.zeros((60,K+1))
levels=np.arange(K+1)
for (gender,j),x in train.groupby(['gender','cell']):
    par=x.first_innings_total.to_numpy(int)[:,None]*levels//K
    dec=.5+.5*np.sign(x.current_runs.to_numpy()[:,None]-par)
    e=np.abs(dec-x.actual_result.to_numpy()[:,None])
    C[int(gender=='male'),int(j)]=x.wt.to_numpy()@(100*e)
    S[int(j)]+=x.wt.to_numpy()@(100*e**2)
dist=100*np.abs(levels-P.reshape(60,1))/(60*K)
# Binary ordered thresholds. Bidirectional edges charge a penalty for group separation.
def fit(cost,coupling=0.):
    U=np.rint(cost.reshape(-1,K+1)*1e6).astype(np.int64)
    I=np.arange(len(U)*K).reshape(-1,6,10,K)
    src=I.size; sink=src+1
    d=np.diff(U,axis=1).ravel()
    big=1+int(np.abs(d).sum())
    assert big<2**31
    neg=np.flatnonzero(d<0); pos=np.flatnonzero(d>0)
    u=[np.full(len(neg),src),pos];v=[neg,np.full(len(pos),sink)]
    c=[-d[neg],d[pos]]
    def edge(a,b,capacity):
        u.append(a.ravel());v.append(b.ravel());c.append(np.full(a.size,capacity))
    edge(I[:,:,:,1:],I[:,:,:,:-1],big)
    edge(I[:,:-1],I[:,1:],big)
    edge(I[:,:,:-1],I[:,:,1:],big)
    penalty=round(coupling*100*1e6/(60*K))
    if coupling:
        edge(I[0],I[1],penalty);edge(I[1],I[0],penalty)
    G=csr_matrix((np.concatenate(c),(np.concatenate(u),np.concatenate(v))),shape=(sink+1,sink+1))
    flow=maximum_flow(G,src,sink)
    R=G-flow.flow
    R.eliminate_zeros()
    side=np.zeros(sink+1,bool)
    side[breadth_first_order(R,src,directed=True,return_predecessors=False)]=True
    grid=side[I].sum(-1)
    assert not side[sink] and (np.diff(grid,axis=1)>=0).all() and (np.diff(grid,axis=2)>=0).all()
    assert np.array_equal(side[I],np.arange(1,K+1)<=grid[...,None])
    obj=U[np.arange(len(U)),grid.ravel()].sum()+penalty*np.abs(grid[0]-grid[-1]).sum()
    assert obj==U[:,0].sum()+d[neg].sum()+flow.flow_value
    return grid
print('Fitting squared-error control...',flush=True)
sq=fit(S+lam*dist)
print('Fitting two coupled competition curves...',flush=True)
coupling=lam/2
h5=fit(C+lam*dist[None,:,:]/2,coupling)
grids={'Public':P[None,:,:],'H4':H[None,:,:],'Squared':sq,'H5':h5}
spec=dict(parent=sha(raw),lambda_public=lam,coupling=coupling,stops=stops,
          order=['female','male'],denominator=K,par_numerators={k:g.tolist() for k,g in grids.items()})
frozen=json.dumps(spec,sort_keys=True).encode()
print('Frozen SHA256',sha(frozen))
for key,g in grids.items():
    print(key,'public shift pp',round(100*np.abs(g-P).mean()/K,5),
          'different from H4 cells',np.sum(g!=H),'of',g.size)
print('H5 female vs male different cells',np.sum(h5[0]!=h5[1]),'of 60')
rows=[]; tables={}
for period,n in [('historical',8956),('later',3810)]:
    x=pd.read_csv(arc.open(period+'_states.csv'),dtype={'match_id':str})
    assert len(x)==n and not x.duplicated(['match_id','checkpoint_over']).any()
    assert not set(train.match_id.astype(str)) & set(x.match_id)
    j=cells(x).to_numpy(int)
    sex=x.gender.eq('male').to_numpy(int)
    for key,g in grids.items():
        par=x.first_innings_total.to_numpy(int)*g.reshape(len(g),60)[sex%len(g),j]//K
        if key in ['Public','H4']: assert np.array_equal(par,x['public' if key=='Public' else 'H4'])
        x[key+'_par']=par
        x[key+'_dec']=.5+.5*np.sign(x.current_runs-par)
        x[key+'_loss']=100*np.abs(x[key+'_dec']-x.actual_result)
    tables[period]=x[['match_id','gender','checkpoint_over','wickets_lost','actual_result']+
                     [k+'_'+s for k in grids for s in ['par','dec','loss']]]
    for candidate,ref in [('Squared','H4'),('H5','H4'),('Squared','Public'),('H5','Public')]:
        a=x[candidate+'_loss'];b=x[ref+'_loss']
        m=x.assign(delta_new=a-b).groupby('match_id').agg(g=('gender','first'),A=('batting_first','first'),
            B=('batting_second','first'),d=('delta_new','mean'))
        group=m.groupby('g').d
        est=group.mean()
        mu=est.mean()
        u=.5*(m.d-group.transform('mean'))/group.transform('size')
        nodes={};pairs={}
        for A,B,v in zip(m.A,m.B,u):
            for country in [A,B]: nodes[country]=nodes.get(country,0)+v
            pair=tuple(sorted([A,B]))
            pairs[pair]=pairs.get(pair,0)+v
        var=sum(v*v for v in nodes.values())-sum(v*v for v in pairs.values())
        df=len(nodes)-1
        se=np.sqrt(var) if var>1e-14 else np.nan
        half=t.ppf(1-.05/16,df)*se
        rows.append(dict(period=period,model=candidate,ref=ref,loss=np.average(a,weights=x.weight),
             delta=mu,women=est['female'],men=est['male'],se=se,low=mu-half,high=mu+half,
             p=2*t.sf(abs(mu/se),df),switches=(x[candidate+'_dec']!=x[ref+'_dec']).sum()))
report=pd.DataFrame(rows).sort_values('p')
report['holm_p']=(report.p*np.arange(8,0,-1)).cummax().clip(upper=1)
print('Negative favours the new model. Eight exploratory tests, simultaneous 95% intervals.')
print(report.sort_index().round(6).to_string(index=False))
path=base/'Part13D_controls.zip'
with zipfile.ZipFile(path,'w',zipfile.ZIP_DEFLATED) as z:
    z.writestr('models.json',frozen)
    z.writestr('results.csv',report.to_csv(index=False))
    for k,x in tables.items(): z.writestr(k+'.csv',x.to_csv(index=False))
print(path)
if 'get_ipython' in globals():
    from IPython.display import display,FileLink
    display(FileLink(str(path)))
