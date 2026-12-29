# PART 13C | Public-table blend controls. One cell; no model refits.
from pathlib import Path
import io, zipfile, hashlib, json
import numpy as np
import pandas as pd
from scipy.stats import t

base=Path('/kaggle/working')
root=base/'DLS_PAPER_2'
freeze=root/'validation_freeze/v1'
def read(name,preferred):
    if preferred.is_file(): return preferred.read_bytes()
    for folder in [base,Path('/kaggle/input')]:
        for p in folder.rglob(name):
            if p.is_file(): return p.read_bytes()
    raise FileNotFoundError('Missing saved file: '+name)
sha=lambda b:hashlib.sha256(b).hexdigest()
name='Part13A_fr6qf44n.zip'
z=zipfile.ZipFile(io.BytesIO(read(name,base/name)))
raw=z.read('locked_model.json')
assert sha(raw)=='a08419c99fec78c619423b8271499c91a00ca1895c79af46fb4639043fe6593e'
lock=json.loads(raw)
name='chase_checkpoints.parquet'
data=read(name,root/'processed'/name)
assert sha(data)==lock['history_sha256'],'Historical file differs from the H4 input'
hist=pd.read_parquet(io.BytesIO(data))
val=hist[(hist['format']=='T20')&(hist.split=='validation')].copy()
assert len(val)==2582 and val.match_id.nunique()==520 and pd.to_datetime(val.date).dt.year.eq(2023).all()
stops=lock['stops']
rem=20-np.array(stops)
def surface(name,folder):
    return np.load(io.BytesIO(read(name,freeze/folder/name)),allow_pickle=False).astype(float)
icc=surface('public_resource_ODI.npy','public_resources')
P=1-np.rint(1000*icc[6*rem,:10])/566
H=np.array(lock['grid'])/lock['denominator']
assert P.shape==H.shape==(6,10)
target=np.abs(H-P).mean()
def prepare(x):
    i=x.checkpoint_over.map(dict(zip(stops,range(6)))).to_numpy(int)
    j=x.wickets_lost.to_numpy(int)
    g=(x.gender=='male').to_numpy(int)
    wt=(.5/x.groupby('gender').match_id.transform('nunique')/x.groupby('match_id').match_id.transform('size')).to_numpy()
    assert np.isclose(wt.sum(),1)
    def assess(Q):
        v=x.first_innings_total.to_numpy()*(Q[i,j] if Q.ndim==2 else Q[g,i,j])
        par=np.floor(np.where(abs(v-np.rint(v))<=1e-8,np.rint(v),v)).astype(int)
        d=.5+.5*np.sign(x.current_runs.to_numpy()-par)
        return par,d,100*abs(d-x.actual_result.to_numpy())
    return wt,assess
wt,score=prepare(val)
_,pub,lp=score(P)
_,h4,lh=score(H)
assert abs(wt@lp-13.07862)<.00002 and abs(wt@lh-12.86452)<.00002
freq=wt@(h4!=pub)
print('H4 validation: shift, switch %, loss',100*target,100*freq,wt@lh)
models={}; controls={}; logs=[]; chosen=[]
for m in ['H1','H2']:
    F=np.stack([1-surface('T20_'+m+'_'+g+'.npy','models')[rem,:10] for g in ['female','male']])
    assert np.isfinite(F).all() and F.min()>=-1e-5 and F.max()<=1.00001
    if m=='H1': assert np.allclose(F[0],F[1])
    models[m]=F
    shift=np.abs(F-P).mean()
    assert shift>0
    def blend(a): return P+a*(F-P)
    def rate(a): return wt@(score(blend(a))[1]!=pub)
    # Along a straight blend, disagreement with Public is nondecreasing.
    lo,hi=0.,1.
    for _ in range(45):
        mid=(lo+hi)/2
        if rate(mid)<freq: lo=mid
        else: hi=mid
    matched=min([lo,hi,1.],key=lambda a:(abs(rate(a)-freq),a))
    # Six validation candidates, including unmodified Public.
    options=[0.,.05,.15,.30,.60,1.]
    for a in options:
        logs.append(dict(model=m,alpha=a,validation_loss=wt@score(blend(a))[2]))
    best=min(options,key=lambda a:(round(wt@score(blend(a))[2],10),a))
    for rule,a in [('shift',min(1.,target/shift)),('switch',matched),('validation',best)]:
        Q=blend(a)
        label=m+'_'+rule
        controls[label]=Q
        chosen.append(dict(control=label,alpha=a,shift_pp=100*np.abs(Q-P).mean(),
            val_switch_pct=100*rate(a),val_loss=wt@score(Q)[2]))
selection=pd.DataFrame(chosen)
print(selection.round(6).to_string(index=False))
# No later outcomes used above.
x=pd.read_csv(z.open('later_states.csv'),dtype={'match_id':str})
assert len(x)==3810 and x.match_id.nunique()==763 and not x.duplicated(['match_id','checkpoint_over']).any()
assert not set(x.match_id)&set(val.match_id.astype(str))
wt,score=prepare(x)
for key,Q in [('Public',P),('H4',H),*models.items()]:
    assert np.array_equal(score(Q)[0],x['H4' if key=='H4' else key+'_par']),key+' par mismatch'
_,pub,lp=score(P)
_,h4,lh=score(H)
print('Later losses: Public',wt@lp,'H4',wt@lh)
results=[]
for label,Q in controls.items():
    _,d,L=score(Q)
    delta=lh-L
    m=x.assign(diff_loss=delta).groupby('match_id').agg(g=('gender','first'),
        a=('batting_first','first'),b=('batting_second','first'),v=('diff_loss','mean'))
    grouped=m.groupby('g').v
    effects=grouped.mean()
    est=effects.mean()
    assert np.isclose(est,wt@delta)
    u=.5*(m.v-grouped.transform('mean'))/grouped.transform('size')
    nodes={}; dyads={}
    for a,b,v in zip(m.a,m.b,u):
        for country in [a,b]: nodes[country]=nodes.get(country,0)+v
        pair=tuple(sorted([a,b]))
        dyads[pair]=dyads.get(pair,0)+v
    var=sum(v*v for v in nodes.values())-sum(v*v for v in dyads.values())
    se=np.sqrt(var) if var>1e-14 else np.nan
    df=len(nodes)-1
    half=t.ppf(1-.05/12,df)*se
    results.append(dict(control=label,loss=wt@L,switch_pct=100*(wt@(d!=pub)),
        H4_minus_control=est,female=effects['female'],male=effects['male'],
        se=se,sim_low=est-half,sim_high=est+half,p=2*t.sf(abs(est/se),df),
        changed=int((h4!=d).sum()),harm=wt@np.maximum(delta,0),benefit=wt@np.maximum(-delta,0)))
report=pd.DataFrame(results).sort_values('p')
report['holm_p']=(report.p*np.arange(6,0,-1)).cummax().clip(upper=1)
print('Later H4 minus control: negative favours H4. Simultaneous 95% intervals.')
print(report.round(6).to_string(index=False))
print('Later H4 switch %',100*(wt@(h4!=pub)))
path=base/'Part13C_controls.zip'
with zipfile.ZipFile(path,'w',zipfile.ZIP_DEFLATED) as arc:
    for key,frame in [('selection',selection),('tuning',pd.DataFrame(logs)),('comparisons',report)]:
        arc.writestr(key+'.csv',frame.to_csv(index=False))
    arc.writestr('H4.json',raw)
    arc.writestr('par_fractions.json',json.dumps({k:v.tolist() for k,v in controls.items()}))
print(path)
if 'get_ipython' in globals():
    from IPython.display import display,FileLink
    display(FileLink(str(path)))
