# Part 15A | Later D/L inventory and single-reduction sensitivity. No refits.
from pathlib import Path
import pandas as pd, numpy as np
import tempfile,zipfile,hashlib,json
base=Path('/kaggle/working')
root=base/'DLS_PAPER_2'
out=Path(tempfile.mkdtemp(dir=base,prefix='Part15A_'))
manifest={}
def get(part,name):
    path=root/part/name
    if not path.exists():
        path=next((p for r in [base,Path('/kaggle/input')] for p in r.rglob(name) if p.is_file()),None)
    if path is None: raise FileNotFoundError(name+' missing from the saved Part 9B/9C or frozen resources')
    manifest[name]=hashlib.sha256(path.read_bytes()).hexdigest()
    return path
def read(part,name):
    x=pd.read_parquet(get('processed/part_'+part,name+'.parquet'))
    x['match_id']=x.match_id.astype(str).str.replace(r'\.0$','',regex=True)
    return x
inv=read('9B','independent_DL_inventory')
audit=read('9C','independent_match_audit')
balls=read('9C','independent_frozen_ball_records')
assert len(inv)==45 and inv.match_id.is_unique and audit.match_id.is_unique
x=audit[audit.match_id.isin(inv.match_id)].copy()
assert len(x)==45 and x.target_runs.gt(0).sum()==44
assert x.groupby(['format','gender']).size().to_dict()=={('ODI','female'):2,('ODI','male'):11,('T20','female'):11,('T20','male'):21}
balls=balls[(balls.innings==2)&balls.match_id.isin(x.match_id)].sort_values(['match_id','event'])
assert not balls.duplicated(['match_id','event']).any()
R=np.rint(1000*np.load(get('validation_freeze/v1/public_resources','public_resource_ODI.npy'),allow_pickle=False)).astype(int)
assert R.shape==(301,11) and R[120,0]==566 and R[300,0]==1000
summary=[]; scenarios=[]
for r in x.sort_values('date').itertuples():
    N={'T20':120,'ODI':300}[r.format]
    b=balls[balls.match_id==r.match_id]
    reasons=[]
    def check(ok,label):
        if pd.isna(ok) or not ok: reasons.append(label)
    check(r.target_runs>0,'target_missing')
    check(pd.notna(r.target_balls) and 0<r.target_balls<N,'no_reduced_allocation')
    check(r.scheduled_overs==N//6 and r.balls_per_over==6,'nonstandard_schedule')
    check(r.regulation_innings==2 and r.super_over_innings==0,'innings_structure')
    check(r.i1_legal_balls==N or (r.i1_legal_balls<N and r.i1_wickets==10),'first_incomplete')
    check(r.i1_total>0,'first_score')
    check(not pd.isna(r.winner) or r.result=='tie','no_result')
    for inn in [1,2]:
        flags=getattr(r,f'i{inn}_flags')
        check(pd.isna(flags) or str(flags).strip()=='',f'innings_{inn}_flags')
        penalty=getattr(r,f'i{inn}_has_penalty')
        check(pd.notna(penalty) and not penalty,f'innings_{inn}_penalty')
    if b.empty: reasons.append('missing_chase')
    else:
        check(b.legal_balls.iloc[-1]==r.i2_legal_balls and b.score.iloc[-1]==r.i2_total,'timeline_mismatch')
    if pd.notna(r.target_balls):
        check(r.i2_legal_balls<=r.target_balls,'past_allocation')
        check(r.i2_legal_balls==r.target_balls or r.i2_wickets==10 or r.i2_total>=r.target_runs,'early_end')
    if pd.notna(r.target_runs):
        implied='tie' if r.i2_total==r.target_runs-1 else (r.batting_second if r.i2_total>=r.target_runs else r.batting_first)
        check(implied==('tie' if r.result=='tie' else r.winner),'result_mismatch')
    row={k:getattr(r,k) for k in ['match_id','date','format','gender','batting_first','batting_second','i1_total','i2_total','i2_legal_balls','i2_wickets','target_runs','target_balls','winner','result']}
    row.update(status='excluded' if reasons else 'scenario_only',reasons='|'.join(reasons),verified=False,
               source_url='',revision_count='',revision_timing='',score_at_break='',wickets_at_break='',original_allocation='',published_target_or_par='')
    if not reasons:
        A,T,F=map(int,[r.target_balls,r.target_runs,r.i1_total])
        denom=int(R[N,0])
        targets=[]
        # Before chase plus every event strictly before the end of a possible restart.
        states=[(0,0,0,0)]+[(int(v.event),int(v.legal_balls),int(v.wickets),int(v.score)) for v in b.iloc[:-1].itertuples()
                              if v.legal_balls<A and v.wickets<10 and v.score<min(F+1,T)]
        for event,u,w,score in states:
            available=denom-int(R[N-u,w])+int(R[A-u,w])
            assert 0<=available<=denom
            pred=F*available//denom+1
            targets.append(pred)
            scenarios.append(dict(match_id=r.match_id,pre_chase=len(targets)==1,event=event,
                balls_used=u,wickets=w,score=score,recorded=T,public_target=pred,
                signed_difference=pred-T,public_already_reached=score>=pred))
        row.update(scenarios=len(targets),pre_target=targets[0],pre_abs_error=abs(targets[0]-T),
                   low=min(targets),high=max(targets),span=max(targets)-min(targets),
                   any_exact=T in targets,inside_range=min(targets)<=T<=max(targets),
                   min_abs_error=min(abs(p-T) for p in targets),max_abs_error=max(abs(p-T) for p in targets))
    summary.append(row)
df=pd.DataFrame(summary)
df.to_csv(out/'all_45_verification.csv',index=False)
pd.DataFrame(scenarios).to_csv(out/'conditional_targets.csv',index=False)
print('Coverage by format and competition')
print(pd.crosstab([df.format,df.gender],df.status))
print('Exclusions may overlap')
print(df.loc[df.status=='excluded','reasons'].str.split('|',regex=False).explode().value_counts())
eligible=df[df.status=='scenario_only']
if len(eligible):
    report=eligible.groupby(['format','gender']).agg(n=('match_id','size'),pre_MAE=('pre_abs_error','mean'),
        median_span=('span','median'),max_span=('span','max'),any_exact=('any_exact','sum'),
        inside_range=('inside_range','sum'),mean_min_gap=('min_abs_error','mean'),mean_max_gap=('max_abs_error','mean'))
    print(report.round(3).to_string())
    report.to_csv(out/'sensitivity.csv')
    print('First records for source verification')
    print(eligible.sort_values('span',ascending=False)[['match_id','date','batting_first','batting_second','target_runs','pre_target','low','high']].head(8).to_string(index=False))
print('Timing independently verified: 0. Scenarios describe sensitivity only.')
(out/'manifest.json').write_text(json.dumps(manifest,indent=2))
path=out.with_suffix('.zip')
with zipfile.ZipFile(path,'w',zipfile.ZIP_DEFLATED) as z:
    for p in out.iterdir():z.write(p,p.name)
print(path)
if 'get_ipython' in globals():
    from IPython.display import display,FileLink
    display(FileLink(str(path)))
