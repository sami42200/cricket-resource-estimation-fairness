# Part 14B | locked T20I model transfer and matched 2026 diagnostic.
# One cell. No refits. Attach the four ZIPs or enable Kaggle Internet.
import io,json,hashlib,zipfile,tempfile,time
from pathlib import Path
from urllib.request import urlopen
import numpy as np, pandas as pd
base=Path('/kaggle/working')
out=Path(tempfile.mkdtemp(prefix='Part14B_',dir=base))
def find(name):
    if (base/name).is_file(): return base/name
    return next((p for r in [base,Path('/kaggle/input')] for p in r.rglob(name) if p.is_file()),None)
def sha(b): return hashlib.sha256(b).hexdigest()
def ids(s):return s.astype(str).str.replace(r'\.0$','',regex=True)
def read(z,name):return pd.read_csv(z.open(name),dtype={'match_id':str})
z=zipfile.ZipFile(find('Part13A_fr6qf44n.zip'))
raw=z.read('locked_model.json')
assert sha(raw)=='a08419c99fec78c619423b8271499c91a00ca1895c79af46fb4639043fe6593e'
lock=json.loads(raw)
H=np.array(lock['grid'])
(out/'locked_model.json').write_bytes(raw)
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

assert lock['stops']==stops and lock['denominator']==K
def evaluate(x,grid):
    i=x.checkpoint_over.map(dict(zip(stops,range(6)))).to_numpy(int)
    j=x.wickets_lost.to_numpy(int)
    par=x.first_innings_total.to_numpy(int)*grid[i,j]//K
    dec=.5+.5*np.sign(x.current_runs.to_numpy()-par)
    return par,dec,100*abs(dec-x.actual_result.to_numpy())
later=read(z,'later_states.csv')
old=read(z,'historical_states.csv')
assert len(later)==3810 and np.array_equal(evaluate(later,H)[0],later.H4)
blocked=set(ids(later.match_id))|set(ids(old.match_id))
hist=find('chase_checkpoints.parquet')
if hist:
    assert sha(hist.read_bytes())==lock['history_sha256']
    blocked.update(ids(pd.read_parquet(hist,columns=['match_id']).match_id))
# Same-match comparison, preserving separate weights within each subset.
roll=find('Part14A_r51hmev4.zip')
if roll:
    with zipfile.ZipFile(roll) as z14:
        r=read(z14,'predictions.csv')
        yeargrid=np.array(json.loads(z14.read('annual_models.json'))['2026']['grid'])
    r=r[r.yr==2026].copy()
    assert r.match_id.nunique()==889 and not r.duplicated(['match_id','checkpoint_over']).any()
    key=['match_id','checkpoint_over','gender','first_innings_total','wickets_lost','current_runs','actual_result']
    same=r.merge(later[key],on=key,validate='1:1')
    assert len(same)==len(later) and same.match_id.nunique()==763
    assert np.array_equal(evaluate(r,yeargrid)[0],r.par_rolling)
    assert np.array_equal(evaluate(r,ref)[0],r.par_public)
    assert np.array_equal(evaluate(old,H)[0],old.H4)
    full=pd.concat([old,later],ignore_index=True)
    full=full[pd.to_datetime(full.date).dt.year==2026]
    assert len(r.merge(full[key],on=key,validate='1:1'))==len(r)==len(full)
    r['locked']=evaluate(r,H)[2]
    r['updated']=evaluate(r,yeargrid)[2]
    r['public']=evaluate(r,ref)[2]
    mask=r.match_id.isin(same.match_id)
    summary=[]
    for label,sub in [('all_2026',r),('later_763',r[mask]),('early_126',r[~mask])]:
        m=sub.groupby(['gender','match_id'])[['public','locked','updated']].mean()
        v=m.groupby(level=0).mean().mean()
        summary.append(dict(sample=label,n=len(m),public=v.public,locked=v.locked,rolling=v.updated,
           locked_minus_public=v.locked-v.public,rolling_minus_public=v.updated-v.public,
           rolling_minus_locked=v.updated-v.locked))
    tab=pd.DataFrame(summary)
    print('2026 MATCHED COMPARISON');print(tab.round(6).to_string(index=False))
    tab.to_csv(out/'matched_2026.csv',index=False)
    change=tab.rolling_minus_public[0]-tab.locked_minus_public[1]
    population=tab.locked_minus_public[0]-tab.locked_minus_public[1]
    print('Change = sample change at locked model + model change on all 889:',change,population,tab.rolling_minus_locked[0])
else: print('Part 14A archive unavailable; skipping only the 2026 diagnostic.')
outs=set('bowled|caught|caught and bowled|lbw|stumped|run out|hit wicket|obstructing the field|hit the ball twice|handled the ball|timed out|retired out'.split('|'))
def require(ok,why):
    if not ok: raise ValueError(why)
def innings(x):
    overs=x.get('overs',[])
    require(overs and not any(x.get(k) for k in ['absent_hurt','forfeited','miscounted_overs']),'flags')
    pen=x.get('penalty_runs',{})
    score=pen.get('pre',0)
    balls=wk=events=0
    states={}
    for i,o in enumerate(overs):
        require(o['over']==i,'sequence')
        legal=0
        for d in o['deliveries']:
            require(legal<6,'extra_event')
            events+=1
            e=d.get('extras',{})
            valid=not (e.get('wides') or e.get('noballs'))
            legal+=valid
            balls+=valid
            runs=d['runs']
            require(runs['total']==runs['batter']+runs['extras'],'run_mismatch')
            score+=runs['total']
            for item in d.get('wickets',[]):
                k=item['kind']
                require(k in outs or k in ['retired not out','absent hurt'],'dismissal_'+k)
                wk+=k in outs
            require(wk<=10,'wicket_count')
            if valid and balls in [30,48,60,72,90,108]:
                states[balls//6]=(score,wk,events)
        require(legal==6 or i==len(overs)-1,'over_length')
    return score+pen.get('post',0),wk,balls,events,states
def parse(obj,mid):
    info=obj['info']
    result=info['outcome']
    require(info['overs']==20 and info.get('balls_per_over',6)==6 and not result.get('method'),'allocation_or_method')
    ix=[x for x in obj.get('innings',[]) if not x.get('super_over')]
    require(len(ix)==2,'innings_count')
    first,second=ix
    S,w,b,_,_=innings(first)
    require(b<=120 and (b==120 or w==10),'first_incomplete')
    t=second.get('target',{})
    require(t.get('runs')==S+1 and t.get('overs')==20,'target')
    final,_,balls,events,states=innings(second)
    y=1 if final>S else (.5 if final==S else 0)
    ok=result.get('result')=='tie' if y==.5 else result.get('winner')==(second if y==1 else first)['team']
    require(ok and result.get('result')!='no result' and balls<=120,'outcome')
    rows=[]
    for o,(score,w,event) in states.items():
        if event>=events or score>S or w>=10: continue
        rows.append(dict(match_id=mid,gender=info['gender'],checkpoint_over=o,current_runs=score,
           wickets_lost=w,first_innings_total=S,actual_result=y,batting_first=first['team'],
           batting_second=second['team'],date=info['dates'][0]))
    require(rows,'no_live_stop')
    return rows

# Date window chosen before reading league outcomes. No league-dependent tuning.
leagues={'ipl':'male','wpl':'female','bbl':'male','wbb':'female'}
manifest=[]; audit=[]; rows=[]; seen=set()
def fetch(code):
    name=code+'_json.zip'
    p=find(name)
    if p and zipfile.is_zipfile(p): return p
    for attempt in range(3):
        try:
            with urlopen('https://cricsheet.org/downloads/'+name,timeout=80) as f: blob=f.read()
            with zipfile.ZipFile(io.BytesIO(blob)) as archive:
                if archive.testzip() is not None: raise ValueError('Bad CRC')
            p=base/name
            p.write_bytes(blob)
            return p
        except Exception as err:
            if attempt==2: raise
            time.sleep(2)
for code,g in leagues.items():
    try: file=fetch(code)
    except Exception as err:
        print('Missing',code+'_json.zip',str(err)[:160]);continue
    print('Processing',file,flush=True)
    manifest.append(dict(league=code,sha256=sha(file.read_bytes()),url='https://cricsheet.org/downloads/'+code+'_json.zip'))
    with zipfile.ZipFile(file) as archive:
        for name in sorted(archive.namelist()):
            if not name.endswith('.json'): continue
            obj=json.loads(archive.read(name));info=obj['info']
            date=info['dates'][0]
            if not '2024-01-01'<=date<='2026-12-21': continue
            mid=Path(name).stem
            assert mid not in seen and mid not in blocked,mid
            seen.add(mid)
            assert info['gender']==g and info['match_type']=='T20' and info.get('team_type','club')=='club',(code,mid)
            season=str(info.get('season',date[:4]))
            try:
                states=parse(obj,mid)
                for st in states: st.update(league=code,season=season)
                rows.extend(states)
                reason='included'
            except (ValueError,KeyError,TypeError,IndexError) as err:
                reason=type(err).__name__+' '+str(err)
            audit.append(dict(league=code,match_id=mid,date=date,season=season,status=reason))
pd.DataFrame(manifest).to_csv(out/'archive_manifest.csv',index=False)
pd.DataFrame(audit).to_csv(out/'eligibility.csv',index=False)
print('Overlap checked against full checkpoint IDs:',bool(hist))
if audit: print(pd.crosstab(pd.DataFrame(audit).league,pd.DataFrame(audit).status).to_string())
if rows:
    x=pd.DataFrame(rows)
    assert not x.duplicated(['match_id','checkpoint_over']).any()
    for k,grid in [('Public',ref),('H4',H)]:
        x[k+'_par'],x[k+'_decision'],x[k]=evaluate(x,grid)
    x['delta']=x.H4-x.Public
    x['changed']=x.H4_decision!=x.Public_decision
    x['harm']=x.delta.clip(lower=0); x['benefit']=(-x.delta).clip(lower=0)
    x.to_csv(out/'club_states.csv',index=False)
    m=x.groupby(['league','season','match_id'],as_index=False).agg(A=('batting_first','first'),B=('batting_second','first'),
        Public=('Public','mean'),H4=('H4','mean'),delta=('delta','mean'),harm=('harm','mean'),benefit=('benefit','mean'),
        affected=('changed','max'),switches=('changed','sum'))
    m.to_csv(out/'club_matches.csv',index=False)
    rng=np.random.default_rng(14041)
    def stats(q,label):
        vals=q.groupby('league')[['Public','H4','delta','harm','benefit']].mean().mean()
        samples=[]
        for _,v in q.groupby('league'):
            a=v.delta.to_numpy()
            samples.append(rng.choice(a,size=(10000,len(a))).mean(axis=1))
        lo,hi=np.quantile(np.mean(samples,axis=0),[.025,.975])
        return dict(group=label,n=len(q),**vals.to_dict(),low=lo,high=hi,affected=m.loc[q.index,'affected'].sum(),switches=q.switches.sum())
    results=[stats(q,l) for l,q in m.groupby('league')]
    if set(m.league)==set(leagues):
        results.append(stats(m,'equal_league'))
        results.append(stats(m[m.league.isin(['wpl','wbb'])],'women'))
        results.append(stats(m[m.league.isin(['ipl','bbl'])],'men'))
        omitted=[]
        for l,q in m.groupby('league'):
            v=m[m.league!=l].groupby('league').delta.mean().mean()
            omitted.append(dict(omit='league',name=l,estimate=v))
            for team in sorted(set(q.A)|set(q.B)):
                keep=m[(m.league!=l)|((m.A!=team)&(m.B!=team))]
                if keep.league.nunique()==4:
                    omitted.append(dict(omit='team',name=l+' '+team,estimate=keep.groupby('league').delta.mean().mean()))
        om=pd.DataFrame(omitted)
        print('Deletion sensitivity',om.groupby('omit').estimate.agg(['min','max']).to_string())
        om.to_csv(out/'omission.csv',index=False)
    else: print('Incomplete league coverage. No pooled external estimate.')
    report=pd.DataFrame(results)
    print('H4 minus Public. Negative favours H4. Descriptive paired match bootstrap within leagues.')
    print(report.round(6).to_string(index=False))
    report.to_csv(out/'external_results.csv',index=False)
    m.groupby(['league','season']).delta.agg(['size','mean']).to_csv(out/'season_results.csv')
else: print('No eligible external states. Check input archives and enable Internet if needed.')
path=out.with_suffix('.zip')
with zipfile.ZipFile(path,'w',zipfile.ZIP_DEFLATED) as f:
    for p in out.iterdir(): f.write(p,p.name)
print(path)
if 'get_ipython' in globals():
    from IPython.display import display,FileLink
    display(FileLink(str(path)))
