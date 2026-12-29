# PART 12A | T20 checkpoint analysis, no model fitting
from pathlib import Path
from collections import defaultdict, Counter
from statistics import mean
from urllib.request import urlopen
import csv, json, io, hashlib, zipfile, tempfile

base=Path('/kaggle/working') if Path('/kaggle/working').is_dir() else Path.cwd()
roots=[Path('/kaggle/input'),base]
stops=[5,8,10,12,15,18]
# ICC Standard Edition, p.8. Rows indexed by overs USED. Units are tenths.
table={5:[452,441,426,405,376,335,278,202,118,47],
8:[376,368,358,343,323,294,251,190,116,47],
10:[321,316,308,298,283,261,228,179,114,47],
12:[264,260,255,248,238,223,199,162,109,47],
15:[172,170,168,165,161,154,143,125,94,46],
18:[72,71,71,70,70,68,66,62,55,37]}
out=Path(tempfile.mkdtemp(prefix='Part12A_',dir=base))
def save(name,rows):
    if not rows: return
    with (out/(name+'.csv')).open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
def find(pattern):
    return next((p for root in roots for p in root.rglob(pattern) if p.is_file()),None)
def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda:f.read(1048576),b''): h.update(block)
    return h.hexdigest()

# Complementary offline analysis. Recover marginal counts at 12 overs.
# Each entry is (loss, signed bias, outright reversal, any mismatch).
primary={'Public':(14.19691,-1.67347,13.11077,15.28305),
'Proportional':(13.39659,-8.22101,12.34638,14.44679),
'H0':(13.52629,-.96953,12.73382,14.31876),
'H1':(14.67906,1.77342,13.76474,15.59338),
'H2':(14.43799,1.63754,13.73143,15.14455),
'H3':(14.43799,1.63754,13.73143,15.14455)}
def counts(value,unit,signed=False):
    # Each match contributes once. Solve the equal-group weighted equation.
    ans=[]
    for f in range(-291 if signed else 0,292):
        m=round((2*value/unit-f/291)*361)
        if (-361 if signed else 0)<=m<=361 and abs(unit*(f/291+m/361)/2-value)<.0000051:
            ans.append((f,m))
    return ans
def marginal():
    rows=[]
    for model,(loss,bias,rev,mis) in primary.items():
        candidates=[]
        for r in counts(rev,100):
            for a in counts(mis,100):
                if any(x>y for x,y in zip(r,a)): continue
                losses=[50*(x+y)/n for x,y,n in zip(r,a,[291,361])]
                if abs(mean(losses)-loss)>.0000051: continue
                candidates.append((r,a,losses))
        assert len(candidates)==1,(model,candidates)
        r,a,l=candidates[0]
        for i,(g,n) in enumerate([('female',291),('male',361)]):
            rows.append(dict(model=model,gender=g,n=n,reversals=r[i],tie_errors=a[i]-r[i],
                             correct=n-a[i],loss=l[i]))
    save('12_over_margins',rows)
    for g in ['female','male']:
        print(g, '12-over losses', {r['model']:round(r['loss'],4) for r in rows if r['gender']==g})
    return rows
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
def load():
    name='independent_scored_decisions.parquet'
    p=find(name)
    if p is None:
        for root in roots:
            for z in root.rglob('REPLICATION_PAPER_2*.zip'):
                with zipfile.ZipFile(z) as arc:
                    member=next((n for n in arc.namelist() if n.split('/')[-1]==name),None)
                    if member:
                        p=io.BytesIO(arc.read(member))
                        break
            if p is not None: break
    if p is not None:
        import pandas as pd
        x=pd.read_parquet(p)
        return x[x['format']=='T20'].to_dict('records'),'Part 9C predictions'
    p=find('t20s_json.zip')
    if p is None:
        p=base/'t20s_json.zip'
        print('Fetching only the T20I archive. No training or tuning.')
        tmp=out/'download.part'
        with urlopen('https://cricsheet.org/downloads/t20s_json.zip',timeout=100) as resp,tmp.open('wb') as f:
            for chunk in iter(lambda:resp.read(1048576),b''): f.write(chunk)
        if not zipfile.is_zipfile(tmp): raise OSError('Invalid Cricsheet download')
        tmp.replace(p)
    rows=[]; audit=[]
    with zipfile.ZipFile(p) as z:
        for name in z.namelist():
            if not name.endswith('.json'): continue
            obj=json.loads(z.read(name))
            info=obj['info']
            if not '2026-03-07'<=info['dates'][0]<='2026-12-21': continue
            mid=Path(name).stem
            try:
                rows.extend(parse(obj,mid))
                reason='included'
            except (ValueError,KeyError) as e: reason=str(e)
            audit.append(dict(match_id=mid,date=info['dates'][0],gender=info['gender'],status=reason))
    save('match_audit',audit)
    print('Archive eligibility:',Counter(a['status'] for a in audit))
    return rows,'Cricsheet reconstructed '+digest(p)
def decision(s,p):
    return 1 if s>p else (.5 if s==p else 0)
def analyze(rows,source,margins):
    print(source)
    (out/'source.txt').write_text(source)
    if not rows:
        print('No eligible rows in this archive. Only offline results available.')
        return
    seen=set()
    for r in rows:
        i,o,s,w,S=[r[k] for k in ['match_id','checkpoint_over','current_runs','wickets_lost','first_innings_total']]
        assert (i,o) not in seen and o in stops and 0<=w<10 and r['actual_result'] in [0,.5,1]
        seen.add((i,o))
        for model,p in [('Public',S*(566-table[o][w])//566),('Proportional',S*o//20)]:
            assert r.get(model+'_par',p)==p
            r[model+'_par']=p
        r['gap']=s-r['Public_par']
        r['band']='0-1' if w<2 else ('2-3' if w<4 else '4+')
        r['required_rate']=round((S+1-s)/(20-o),4)
    save('states',rows)
    pairs=[('Public','Proportional')]
    if source=='Part 9C predictions':
        pairs.extend([('Public','H1'),('Public','H2'),('H1','H2')])
    summary=[]; cells=[]; switches=[]; checks=[]
    for g,n,ns,n12,lp,lr in [('female',337,1698,291,11.94609,13.02918),('male',426,2112,361,12.80125,12.72496)]:
        rr=[r for r in rows if r['gender']==g]
        J=Counter(r['match_id'] for r in rr)
        alive={r['match_id'] for r in rr if r['checkpoint_over']==12}
        def check(metric,got,expected):
            checks.append(dict(gender=g,metric=metric,observed=got,expected=expected,passed=abs(got-expected)<.000006))
        check('matches',len(J),n)
        check('stops',len(rr),ns)
        check('live12',len(alive),n12)
        if not J: continue
        for m,expected in [('Public',lp),('Proportional',lr)]:
            check(m,sum(100*abs(decision(r['current_runs'],r[m+'_par'])-r['actual_result'])/J[r['match_id']] for r in rr)/len(J),expected)
        for a,b in pairs:
            label=b+' minus '+a
            bins=defaultdict(list)
            for r in rr:
                i,o,s,y=[r[k] for k in ['match_id','checkpoint_over','current_runs','actual_result']]
                x,z=[decision(s,r[m+'_par']) for m in [a,b]]
                d=100*(abs(z-y)-abs(x-y))
                if x!=z:
                    switches.append(dict(pair=label,match_id=i,gender=g,over=o,score=s,wickets=r['wickets_lost'],
                      total=r['first_innings_total'],public_gap=r['gap'],base_par=r[a+'_par'],candidate_par=r[b+'_par'],
                      base=x,candidate=z,result=y,delta=d,contribution=d/J[i]/len(J)))
                keys=['all',str(o)]
                if i in alive:
                    keys.append('all_live12')
                    if o==5: keys.append('5_live12')
                for key in keys:
                    bins[key].append((i,d,x!=z,1/J[i] if key.startswith('all') else 1))
                bins[(o,r['band'],'near' if abs(r['gap'])<=5 else 'far')].append((i,d,x!=z,1/J[i]))
            for key,items in bins.items():
                denom=sum(t[3] for t in items)
                harm=sum(max(0,d)*v for _,d,_,v in items)
                gain=sum(max(0,-d)*v for _,d,_,v in items)
                stats=dict(gender=g,pair=label,matches=len({t[0] for t in items}),stops=len(items),
                  changed=sum(t[2] for t in items),affected=len({t[0] for t in items if t[2]}),
                  harm=harm/denom,benefit=gain/denom,net=(harm-gain)/denom)
                if isinstance(key,tuple):
                    cells.append(dict(**stats,over=key[0],wickets=key[1],gap=key[2],contribution=(harm-gain)/len(J)))
                else: summary.append(dict(**stats,scope=key))
            for m in [a,b]:
                mm=next(r for r in margins if r['gender']==g and r['model']==m)
                actual=[abs(decision(r['current_runs'],r[m+'_par'])-r['actual_result']) for r in rr if r['checkpoint_over']==12]
                check(m+' reversals12',actual.count(1),mm['reversals'])
                check(m+' tie_errors12',actual.count(.5),mm['tie_errors'])
    save('comparisons',summary)
    save('state_cells',cells)
    save('changed_stops',switches)
    save('checks',checks)
    failed=[x for x in checks if not x['passed']]
    print('CHECKS:',failed or 'Recorded summaries agree. This cannot verify identical match IDs.')
    if failed: print('Treat as a separate cohort. Do not merge with Part 9C.')
    for r in summary:
        if r['scope'] in ['all','5','5_live12','12','all_live12']:
            print(r['gender'],r['pair'],r['scope'],'n',r['matches'],'changed',r['changed'],'net pp',round(r['net'],5))
    for g in ['female','male']:
        print('Largest absolute contributions:',g)
        for x in sorted([x for x in cells if x['gender']==g and x['pair']==pairs[0][1]+' minus Public'],key=lambda x:-abs(x['contribution']))[:4]:
            print(x['over'],x['wickets'],x['gap'],'n',x['matches'],'contribution',round(x['contribution'],4))

def main():
    margins=marginal()
    try:
        rows,source=load()
        analyze(rows,source,margins)
    except (OSError,zipfile.BadZipFile) as e:
        print('Archive unavailable:',e,'Attach t20s_json.zip or Part 9C predictions for state analysis.')
    archive=out.with_suffix('.zip')
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
        for p in out.iterdir():
            if p.suffix in ['.txt','.csv']: z.write(p,p.name)
    print(archive)
    if 'get_ipython' in globals():
        from IPython.display import FileLink,display
        display(FileLink(str(archive)))
if __name__=='__main__': main()
