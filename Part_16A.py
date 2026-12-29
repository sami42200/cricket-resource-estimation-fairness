# Part 16A | Decision-boundary exposure. One Kaggle cell. No fitting or downloads.
from pathlib import Path
import io, json, zipfile, hashlib, tempfile, itertools
import pandas as pd
import numpy as np
from scipy.stats import t

base=Path('/kaggle/working')
roots=[base,Path('/kaggle/input')]
H4_SHA='a08419c99fec78c619423b8271499c91a00ca1895c79af46fb4639043fe6593e'
overs=[5,8,10,12,15,18]
models=['Proportional','H0','H1','H2','H3']
keys=['match_id','gender','batting_first','batting_second','checkpoint_over',
      'wickets_lost','first_innings_total','current_runs','actual_result']
pars=[m+'_par' for m in ['Public']+models]
def digest(b): return hashlib.sha256(b).hexdigest()
def need(ok,msg):
    if not ok: raise ValueError(msg)
def paths(pattern):
    return [p for r in roots if r.exists() for p in sorted(r.rglob(pattern)) if p.is_file()]
def pick(raw,filename,source,lock):
    if filename.endswith('.parquet'):
        a=pd.read_parquet(io.BytesIO(raw))
        a=a.loc[a['format']=='T20'].copy()
    else:
        a=pd.read_csv(io.BytesIO(raw),dtype={'match_id':str},low_memory=False)
    a=a[keys+pars+(['H4'] if 'H4' in a and lock else [])].copy()
    a['match_id']=a.match_id.astype('string').str.replace(r'\.0$','',regex=True)
    need(len(a)==3810 and not a.isna().any().any(),'Incomplete or wrong checkpoint data')
    for c in keys[4:]+pars:
        v=pd.to_numeric(a[c],errors='raise')
        if c!='actual_result':
            need(np.isfinite(v).all() and (v%1==0).all(),c+' must be integer')
            v=v.astype('int64')
        a[c]=v
    need(not a.duplicated(['match_id','checkpoint_over']).any(),'Duplicate checkpoints')
    need(a.checkpoint_over.isin(overs).all() and a.wickets_lost.between(0,9).all(),'Bad checkpoint')
    need(a.actual_result.isin([0,.5,1]).all() and a.current_runs.between(0,a.first_innings_total).all(),'Invalid result or score')
    need(a.groupby('gender').size().to_dict()=={'female':1698,'male':2112},'Wrong competition counts')
    need(a.groupby('gender').match_id.nunique().to_dict()=={'female':337,'male':426},'Wrong match counts')
    need(a.groupby('match_id')[['gender','actual_result','batting_first','batting_second','first_innings_total']].nunique().eq(1).all().all(),'Inconsistent match metadata')
    need((a.checkpoint_over==12).sum()==652,'Unexpected 12-over sample')
    a=a.sort_values(['match_id','checkpoint_over']).reset_index(drop=True)
    meta=dict(source=source,data_sha256=digest(raw),H4_sha256=None)
    if lock is not None:
        need(digest(lock)==H4_SHA,'Wrong H4 fingerprint')
        h=json.loads(lock)
        ix=a.checkpoint_over.map({v:i for i,v in enumerate(h['stops'])}).to_numpy()
        calc=a.first_innings_total.to_numpy()*np.array(h['grid'])[ix,a.wickets_lost.to_numpy()]//h['denominator']
        if 'H4' in a: need(np.array_equal(calc,a.H4),'Saved H4 scores disagree with frozen grid')
        a['H4_par']=calc
        meta['H4_sha256']=H4_SHA
    # Check the saved results, without fitting or changing any parameters.
    weights=.5/a.groupby('gender').match_id.transform('nunique')/a.groupby('match_id').match_id.transform('size')
    def act(m): return .5+.5*np.sign(a.current_runs-a[m+'_par'])
    public=act('Public')
    loss=100*abs(public-a.actual_result)
    need(abs(weights@loss-12.373672)<.00001,'Public loss mismatch')
    for m,n,k,delta in [('H1',321,196,1.95802),('H2',310,188,1.99477),('H4',157,124,-.162177)]:
        if m+'_par' not in a:continue
        sw=act(m)!=public
        need(sw.sum()==n and a.loc[sw,'match_id'].nunique()==k,m+' switch mismatch')
        need(abs(weights@(100*abs(act(m)-a.actual_result)-loss)-delta)<.00002,m+' loss mismatch')
    return a,meta

def load_part16():
    # Accept both original Kaggle archives and extracted files.
    names=['later_states.csv','states.csv','independent_scored_decisions.parquet']
    archives=list(dict.fromkeys(p for pattern in ['*13A*.zip','*12A*.zip','*13B*.zip','*REPLICATION*.zip','*.zip']
                                for p in paths(pattern)))
    inputs=[];locks=[]
    for name in names+['locked_model.json']:
        for p in paths(name):
            if name=='locked_model.json':
                b=p.read_bytes()
                if digest(b)==H4_SHA:locks.append(b)
            else:inputs.append((names.index(name),str(p),p,None))
    for p in archives:
        if p.name.lower() in ['t20s_json.zip','odis_json.zip','ipl_json.zip','wpl_json.zip','wbb_json.zip','bbl_json.zip']:continue
        try:
            with zipfile.ZipFile(p) as z:
                for member in z.namelist():
                    f=member.split('/')[-1]
                    if f=='locked_model.json':
                        b=z.read(member)
                        if digest(b)==H4_SHA:locks.append(b)
                    elif f in names:inputs.append((names.index(f),p.name+'!'+member,p,member))
        except (OSError,zipfile.BadZipFile,RuntimeError) as e:print('Skipped',p.name,str(e)[:90])
    for rank,source,p,member in sorted(inputs,key=lambda r:r[0]):
        try:
            if member is None: raw=p.read_bytes()
            else:
                with zipfile.ZipFile(p) as z:raw=z.read(member)
            return pick(raw,names[rank],source,locks[0] if locks else None)
        except Exception as e:print('Rejected',source,str(e)[:150])
    raise FileNotFoundError('No verified 3,810-row input. Attach Part13A_fr6qf44n.zip, or original Part12A__w6n88ff.zip, or independent_scored_decisions.parquet. GitHub summary tables alone cannot recover paired states.')

df,meta=load_part16()
if 'H4_par' in df:models.append('H4')
else:print('H4 omitted: frozen locked_model.json unavailable. All other comparisons will run.')
print('PART 16A |',meta['source'])
print('Verified 763 chases / 3,810 checkpoints. No model refits.')
out=Path(tempfile.mkdtemp(prefix='Part16A_',dir=base))
mi,ids=pd.factorize(df.match_id,sort=False)
n=len(ids)
teams=df.drop_duplicates('match_id').set_index('match_id').loc[ids]
female=(teams.gender=='female').to_numpy()
J=np.bincount(mi)
G={'balanced':np.where(female,.5/female.sum(),.5/(~female).sum()),
   'female':female/female.sum(),'male':(~female)/(~female).sum()}
A,B=teams.batting_first.to_numpy(),teams.batting_second.to_numpy()
nodes,uni=pd.factorize(np.r_[A,B])
pair=pd.factorize(pd.Index(['|'.join(sorted([a,b])) for a,b in zip(A,B)]))[0]
def dyadic(u,active):
    # Independent match scores are summed within countries, subtracting country-pair duplication.
    scores=np.bincount(nodes,weights=np.r_[u,u])
    pairs=np.bincount(pair,weights=u)
    v=scores@scores-pairs@pairs
    count=len(np.unique(nodes[np.r_[active,active]]))
    if count<3 or v<=1.e-14:return np.nan
    return float(t.ppf(.975,count-1)*np.sqrt(v))
score=df.current_runs.to_numpy()
y=df.actual_result.to_numpy()
pub=df.Public_par.to_numpy()
over=df.checkpoint_over.to_numpy()
bands=['0-1','>1-3','>3-5','>5-10','>10-20','>20']
def band(r):return np.array(bands)[np.searchsorted([1,3,5,10,20],r,side='left')]
def decision(p):return .5+.5*np.sign(score-p)
def count_by_match(v):return np.bincount(mi,weights=v,minlength=n)
def save(name,x):
    pd.DataFrame(x).to_csv(out/(name+'.csv'),index=False,float_format='%.10g')
summary=[];boundary=[];heat=[];audit=[];match_rows=[];transitions=[];cumulative=[]
for model,ref in [(m,'Public') for m in models]+[('H2','H1')]:
    p=df[ref+'_par'].to_numpy()
    q=df[model+'_par'].to_numpy()
    a,b=decision(p),decision(q)
    changed=a!=b
    delta=100*(abs(b-y)-abs(a-y))
    flip=abs(a-b)==1
    tie=abs(a-b)==.5
    better=delta<0;worse=delta>0
    crossing=(p!=q)&(score>=np.minimum(p,q))&(score<=np.maximum(p,q))
    need(np.array_equal(changed,crossing),'Boundary identity failed')
    need(np.array_equal(flip|tie,changed) and np.all(delta[~changed]==0),'Transition check failed')
    dmatch=count_by_match(delta)/J
    affected=count_by_match(changed)>0
    dist=abs(score-pub)
    mid=abs(score-(p+q)/2)
    common={'candidate':model,'reference':ref}
    cp=df[keys].copy()
    cp=cp.assign(candidate=model,reference=ref,public_par=pub,ref_par=p,candidate_par=q,
                 public_margin=score-pub,midpoint_distance=mid,public_band=band(dist),
                 midpoint_band=band(mid),par_shift=q-p,ref_decision=a,candidate_decision=b,
                 switch=changed,winner_flip=flip,tie_change=tie,loss_change=delta,
                 balanced_weight=G['balanced'][mi]/J[mi])
    audit.append(cp)
    mr=teams[['gender','batting_first','batting_second']].copy().reset_index()
    mr=mr.assign(candidate=model,reference=ref,stops=J,switches=count_by_match(changed).astype(int),
                 net_loss_change=dmatch,affected=affected)
    match_rows.append(mr)
    for g,gw in G.items():
        active=gw>0
        v=gw[mi]/J[mi]
        use=v>0
        total=float(gw@dmatch)
        u=gw*dmatch
        for sex in [female,~female]:
            sub=sex&active
            if sub.any():u[sub]-=gw[sub]*dmatch[sub].mean()
        half=dyadic(u,active)
        def stats(mask):
            mask=mask&use
            w=v*mask
            mass=w.sum()
            sw=mask&changed
            gain=w@np.maximum(-delta,0)
            harm=w@np.maximum(delta,0)
            return dict(**common,group=g,stops=int(mask.sum()),matches=len(np.unique(mi[mask])),
                exposure_pct=100*mass,switches=int(sw.sum()),affected=len(np.unique(mi[sw])),
                winner_flips=int((mask&flip).sum()),tie_changes=int((mask&tie).sum()),
                improved=int((mask&better).sum()),worsened=int((mask&worse).sum()),
                neutral_switches=int((sw&(delta==0)).sum()),
                raw_switch_pct=100*sw.sum()/mask.sum() if mask.any() else np.nan,
                weighted_switch_pct=100*(w@changed)/mass if mass else np.nan,
                benefit_pp=gain,harm_pp=harm,net_contribution_pp=harm-gain,
                within_band_delta_pp=(harm-gain)/mass if mass else np.nan)
        r=stats(use)
        exposed=active&affected
        need(abs(total-r['net_contribution_pp'])<1e-8,'Weight reconciliation failed')
        summary.append(dict(**r,low=total-half,high=total+half,
            affected_pct=100*exposed.sum()/active.sum(),
            net_better_matches=int((exposed&(dmatch<0)).sum()),
            net_worse_matches=int((exposed&(dmatch>0)).sum()),
            net_neutral_matches=int((exposed&(dmatch==0)).sum()),
            affected_mean_benefit_pp=-total/gw[exposed].sum() if exposed.any() else np.nan))
        for x1,x2,x3 in itertools.product([0,.5,1],repeat=3):
            m=use&(a==x1)&(b==x2)&(y==x3)
            if m.any():transitions.append(dict(**common,group=g,reference_decision=x1,
                candidate_decision=x2,completed_result=x3,stops=int(m.sum()),weight_pct=100*v[m].sum()))
        for method,distance in [('public',dist),('midpoint',mid)]:
            bins=band(distance)
            rows=[dict(**stats(bins==k),distance=method,band=k) for k in bands]
            need(sum(z['switches'] for z in rows)==r['switches'],'Switch reconciliation failed')
            need(abs(sum(z['net_contribution_pp'] for z in rows)-total)<1e-8,'Band loss mismatch')
            boundary.extend(rows)
            for cut in [1,3,5,10,20]:
                z=stats(distance<=cut)
                cumulative.append(dict(**z,distance=method,within_runs=cut,
                    share_of_switches_pct=100*z['switches']/r['switches'] if r['switches'] else np.nan))
            for o in overs:
                for k in bands:
                    heat.append(dict(**stats((bins==k)&(over==o)),distance=method,band=k,over=o))
S=pd.DataFrame(summary)
D=pd.DataFrame(boundary)
C=pd.DataFrame(cumulative)
for f,x in [('summary',S),('distance_bands',D),('cumulative',C),('over_by_distance',heat),
            ('decision_transitions',transitions),('match_changes',pd.concat(match_rows)),
            ('checkpoint_audit',pd.concat(audit))]:save(f,x)
print('\nA. BALANCED | positive net contribution means worse agreement')
print(S.loc[S.group=='balanced',['candidate','reference','switches','affected','winner_flips',
      'tie_changes','improved','worsened','neutral_switches','benefit_pp','harm_pp',
      'net_contribution_pp','low','high']].round(4).to_string(index=False))
print('\nB. H2 and locked H4 versus Public | absolute public margin')
sel=(D.group=='balanced')&(D.reference=='Public')&D.candidate.isin(['H2','H4'])&(D.distance=='public')
print(D.loc[sel,['candidate','band','stops','switches','winner_flips','tie_changes',
      'weighted_switch_pct','benefit_pp','harm_pp','net_contribution_pp']].round(4).to_string(index=False))
print('\nC. Within five runs | both distance definitions')
sel=(C.group=='balanced')&(C.reference=='Public')&(C.within_runs==5)
print(C.loc[sel,['candidate','distance','stops','exposure_pct','switches',
      'share_of_switches_pct','net_contribution_pp']].round(3).to_string(index=False))
print('\nD. Match-level direction in affected chases')
sel=S.candidate.isin(['H2','H4'])&(S.reference=='Public')
print(S.loc[sel,['candidate','group','affected','net_better_matches','net_worse_matches',
      'net_neutral_matches','affected_mean_benefit_pp']].round(4).to_string(index=False))
meta.update(models=models,overs=overs,rows=len(df),matches=n,pandas=pd.__version__,numpy=np.__version__,
            sha256={f.name:digest(f.read_bytes()) for f in out.glob('*.csv')})
(out/'manifest.json').write_text(json.dumps(meta,indent=2))
(out/'README.txt').write_text("""Exploratory Part 16A. No training. Decisions 0, 0.5, 1 mean defender, tie, chaser.
Primary description: H2 vs Public. Also H4 if the locked grid is available.
An affected match has one or more different decisions. A switch includes ties.
Winner flips exclude ties. A neutral switch can occur if the completed outcome is tied.
Raw counts are unweighted. Balanced weights are 0.5 / matches in competition / stops in match.
Within a band, retained weights are renormalised together. These conditional estimates
reflect the competition mix among exposed stops. Empty cells have undefined rates.
Public bands use distance to public par even in H2 vs H1. Midpoint uses the mean of
the two integer pars and allows half runs. Upper endpoints are included.
A switch requires different pars with the score between them, endpoints included.
Concentration near par is partly mathematical. Neither definition independently measures
competitiveness. This analysis does not estimate win probability, regret or fairness.
Net contributions = harm minus benefit, in loss points. They sum across disjoint bands.
Cumulative rows overlap. Do not sum affected matches across bands, stages or models.
Affected mean benefit = negative weighted mean loss change among affected matches.
Low/high are nominal 95% country-dyadic intervals on overall net loss changes only,
conditional on fitted rules, with no multiplicity adjustment. Missing if variance is
nonpositive. Within-band rates are descriptive. The data overlap earlier analyses.
Checkpoint and match files repeat each record once per comparison.
""",encoding='utf8')
print('\nVerified all decompositions. Output directory:',out)
from IPython.display import display,FileLink
for f in sorted(out.iterdir()):display(FileLink(str(f)))
