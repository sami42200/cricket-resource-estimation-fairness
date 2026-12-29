# PART 13B - paired comparisons of locked H4. One cell, no model fitting.
from pathlib import Path
import hashlib, zipfile, io, json
import pandas as pd
import numpy as np
from scipy.stats import t

base=Path('/kaggle/working')
name='Part13A_fr6qf44n.zip'
src=base/name
if not src.exists():
    src=next(Path('/kaggle/input').rglob(name),None)
if src is None:
    raise FileNotFoundError('Attach Part13A_fr6qf44n.zip as a Kaggle input.')
with zipfile.ZipFile(src) as z:
    raw=z.read('locked_model.json')
    sha=hashlib.sha256(raw).hexdigest()
    assert sha=='a08419c99fec78c619423b8271499c91a00ca1895c79af46fb4639043fe6593e','Unexpected H4 file'
    model=json.loads(raw)
    df=pd.read_csv(z.open('later_states.csv'),dtype={'match_id':str})
refs=['Public','Proportional','H0','H1','H2','H3']
assert len(df)==3810 and not df.duplicated(['match_id','checkpoint_over']).any()
assert df.groupby('gender').match_id.nunique().to_dict()=={'female':337,'male':426}
assert df.groupby('match_id')[['gender','batting_first','batting_second','actual_result']].nunique().eq(1).all().all()
assert df.actual_result.isin([0,.5,1]).all()
grid=np.array(model['grid'])
ix=df.checkpoint_over.map({o:i for i,o in enumerate(model['stops'])})
assert np.array_equal(df.H4,df.first_innings_total.to_numpy()*grid[ix.to_numpy(),df.wickets_lost.to_numpy()]//model['denominator'])
assert np.array_equal(df.public,df.Public_par)
print('Verified H4',sha)
def decision(p):
    assert p.notna().all()
    return .5+.5*np.sign(df.current_runs-p)
h=decision(df.H4)
m=df.groupby('match_id')[['gender','batting_first','batting_second']].first()
wt=.5/df.groupby('gender').match_id.transform('nunique')/df.groupby('match_id').match_id.transform('size')
assert np.allclose(wt,df.weight)
result=[]; omit=[]; paths=[]
for ref in refs:
    a=decision(df[ref+'_par'])
    d=100*((h-df.actual_result).abs()-(a-df.actual_result).abs())
    m['d']=d.groupby(df.match_id).mean()
    for group in ['balanced','female','male','female_minus_male']:
        f=m.gender.eq('female')
        weights={'balanced':(.5,.5),'female':(1,0),'male':(0,1),'female_minus_male':(1,-1)}[group]
        w=pd.Series(np.where(f,weights[0]/337,weights[1]/426),index=m.index)
        est=w@m.d
        u=w*(m.d-m.groupby('gender').d.transform('mean'))
        nodes={}; pairs={}
        for A,B,v in zip(m.batting_first[w!=0],m.batting_second[w!=0],u[w!=0]):
            nodes[A]=nodes.get(A,0)+v
            nodes[B]=nodes.get(B,0)+v
            pair=tuple(sorted([A,B]))
            pairs[pair]=pairs.get(pair,0)+v
        var=sum(v*v for v in nodes.values())-sum(v*v for v in pairs.values())
        se=np.sqrt(var) if var>1e-14 else np.nan
        dof=len(nodes)-1
        half=t.ppf(.975,dof)*se
        result.append(dict(reference=ref,group=group,delta=est,se=se,low=est-half,
            high=est+half,p=2*t.sf(abs(est/se),dof),countries=len(nodes)))
    for country in nodes:
        keep=(m.batting_first!=country)&(m.batting_second!=country)
        omit.append(dict(reference=ref,country=country,delta=m[keep].groupby('gender').d.mean().mean()))
    for label,mask in [('all',h.notna()),('H4 agrees with Public',h==decision(df.public)),
                       ('H4 differs from Public',h!=decision(df.public))]:
        change=mask&(a!=h)
        harm=wt@(mask*d.clip(lower=0))
        benefit=wt@(mask*(-d).clip(lower=0))
        paths.append(dict(reference=ref,subset=label,changed_stops=change.sum(),
            affected_matches=df.loc[change,'match_id'].nunique(),harm=harm,benefit=benefit,net=harm-benefit))
    assert np.isclose(paths[-3]['net'],paths[-2]['net']+paths[-1]['net'])
    assert np.isclose(paths[-3]['net'],result[-4]['delta'])
alltests=pd.DataFrame(result)
bal=alltests[alltests.group=='balanced'].copy().sort_values('p')
k=len(refs)
bal['holm_p']=(bal.p*np.arange(k,0,-1)).cummax().clip(upper=1)
half=t.ppf(1-.05/(2*k),bal.countries-1)*bal.se
bal['sim_low']=bal.delta-half
bal['sim_high']=bal.delta+half
leave=pd.DataFrame(omit)
split=pd.DataFrame(paths)
print('H4 minus reference. Negative favours H4. Six exploratory tests.')
print(bal.round(6).to_string(index=False))
print('Country exclusion ranges')
print(leave.groupby('reference').delta.agg(['min','max']).round(5))
print('Contributions to total H4 minus reference loss')
print(split[split.reference.isin(['Public','H1','H2'])].round(5).to_string(index=False))
out=base/'Part13B_paired.zip'
with zipfile.ZipFile(out,'w',zipfile.ZIP_DEFLATED) as z:
    for key,x in [('balanced',bal),('all_nominal',alltests),('leave_country_out',leave),('switches',split)]:
        z.writestr(key+'.csv',x.to_csv(index=False))
    z.writestr('locked_model.json',raw)
print(out)
if 'get_ipython' in globals():
    from IPython.display import display,FileLink
    display(FileLink(str(out)))
