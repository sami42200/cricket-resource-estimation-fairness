import sys,csv,io,json,zipfile,pathlib,hashlib,collections,statistics
P=pathlib.Path
base=P(__file__).resolve().parent
src=P(sys.argv[1])
out=P(sys.argv[2]) if len(sys.argv)>2 else P('results')
out.mkdir(exist_ok=True)
links=json.loads((base/'evidence.json').read_text(encoding='utf-8-sig'))
if src.is_dir():
 def read(k):
  with (src/(k+'.csv')).open(encoding='utf-8-sig',newline='') as f: return list(csv.DictReader(f))
 r=read('all_45_verification')
 c=read('conditional_targets')
else:
 with zipfile.ZipFile(src) as z:
  assert z.testzip() is None
  def read(k):return list(csv.DictReader(io.StringIO(z.read(k+'.csv').decode('utf-8-sig'))))
  r=read('all_45_verification')
  c=read('conditional_targets')
assert len(r)==45 and len(set(x['match_id'] for x in r))==45
ids='1525653 1526566 1528302 1531698 1531699 1528277 1531702 1532651 1538455 1532480 1543373 1546384 1545676 1545677 1549531 1552917 1525657 1554570 1539437 1539438 1528708 1539521'.split()
assert [x['match_id'] for x in r if x['status']=='scenario_only']==ids
assert [r[int(i)]['match_id'] for i in links]==ids
# tuple = legal balls, runs, wickets. The evidence describes a stop, not necessarily all revisions.
single={1:(39,27,3),9:(25,36,1),12:(120,77,3),13:(0,0,0),25:(22,24,2),26:(41,41,2)}
multi={33:[(129,76,3)],39:[(65,54,1),(72,64,1)],41:[(36,53,3),(52,91,3)]}
# signed margin for chaser
terminal={2:-40,4:-28,8:-102,20:19,21:-86,28:-6,29:-91,34:-6,36:-45,37:-7,40:4,43:-64}
notes={
1:'BSS reports original target 275, hail at 27/3 and restart with 243 required in 32 overs.',
2:'Cricket Australia reports rain ended the chase at drinks. The final 102 threshold differs from the original chase of 212.',
4:'Commentary places the rain stop between the last delivery and the result. Terminal classification inferred from sequence.',
8:'Kathmandu Post reports abandonment at 155/7 after 36.5 overs.',
9:'Two reports agree on the interruption and restart with 255 required in 38 overs.',
10:'Rain interrupted Bangladesh batting. Both teams were given 15 overs. Bangladesh were all out in 14.2. Exclude from a full first-innings model.',
12:'NDTV locates the break after over 20. ICC confirms 221 to win in 39 overs and 218/7 at close.',
13:'Commentary places rain between innings. Eight-over target 81. Check for any further revision before treating this as a single cut.',
20:'Onlinekhabar gives par 95 and reports no resumption after 114/2. Match date retained from input.',
21:'ABC reports lightning and rain ended play at 191/9 after 42.2 overs.',
25:'Indexed live snapshot at 24/2, followed by play to five overs. Snapshot may change. Check whether any cut preceded this stop.',
26:'Commentary places rain between 6.5 and 6.6. Final allocation 15 overs. Check original allocation and any earlier reduction.',
28:'Rain stop followed by result in commentary. Terminal classification inferred from sequence.',
29:'ICC describes rain at 24/5. Commentary lists the result after the stoppage.',
33:'Two interruptions reported. One located at 76/3. Need the other stop and allocation history.',
34:'Rain stop followed by result in commentary. Terminal classification inferred from sequence.',
36:'Cricket Australia reports game-ending rain. AP gives 45 runs, consistent with the file. SuperSport gives 47. Retain discrepancy.',
37:'Commentary places rain before result. ICC confirms final score and margin. Terminal classification inferred from sequence.',
39:'Two stops recorded. Final allocation 32 overs. Recover interim allocation before replay.',
40:'Commentary gives par 109 at the stop. ICC confirms 110 threshold, 113/7 and four-run margin.',
41:'AAP reports three disruptions. Two states located. Further timing and allocation history required.',
43:'BSS reports rain ended play after 19 overs in pursuit of 178. Secondary report also labels 172 a revised target. Check match log before formal replay.'}
audit=[];comp=[];events=[]
def write(name,data):
 with (out/name).open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
for i,x in enumerate(r):
 if x['status']!='scenario_only':continue
 key=x['match_id'];t=int(float(x['target_runs']));urls=links[str(i)]
 assert all(u.startswith('https://') for u in urls)
 label='terminal_sequence' if i in (4,28,34,37) else 'terminal_report' if i in terminal else 'multiple_stops' if i in multi else 'first_innings_cut' if i==10 else 'interval_candidate' if i==13 else 'mid_chase_candidate'
 head={k:x[k] for k in 'match_id date format gender batting_first batting_second'.split()}
 row={**head,'classification':label,**{k:x[k] for k in 'i1_total i2_total i2_wickets i2_legal_balls target_runs target_balls pre_target any_exact'.split()},'derived_terminal_par':'','signed_chaser_margin':'','evidence_note':notes[i],**{'url_'+str(j+1):u for j,u in enumerate(urls+['']*(3-len(urls)))}}
 audit.append(row)
 if i in terminal:
  assert int(x['i2_legal_balls'])==int(float(x['target_balls']))
  par=int(x['i2_total'])-terminal[i]
  assert par==t-1 and (terminal[i]>0)==(x['winner']==x['batting_second'])
  row.update(derived_terminal_par=par,signed_chaser_margin=terminal[i])
 for b,s,w in ([single[i]] if i in single else multi.get(i,[])):
  matches=[a for a in c if a['match_id']==key and tuple(int(a[k]) for k in ('balls_used','score','wickets'))==(b,s,w)]
  assert len(matches)==1,(key,matches)
  a=matches[0]
  event={**head,'classification':label,'balls':b,'over_ball':f'{b//6}.{b%6}','runs':s,'wickets':w,'event':a['event'],'timing_source':urls[1 if i in (33,41) else 0]}
  events.append(event)
  if i in single:
   p=int(a['public_target']);assert int(a['recorded'])==t and int(a['signed_difference'])==p-t
   comp.append({**event,'recorded':t,'public_single_cut':p,'signed_gap':p-t,'absolute_gap':abs(p-t),'any_exact_in_15A':x['any_exact'],'pre_target':int(float(x['pre_target'])),'target_source':urls[-1]})
assert len(audit)==22 and len(comp)==6
write('audit_22.csv',audit);write('conditional_6.csv',comp);write('located_events.csv',events);write('excluded_23_unchanged.csv',[x for x in r if x['status']!='scenario_only'])
print((str(src) if src.is_dir() else hashlib.sha256(src.read_bytes()).hexdigest()),collections.Counter(x['classification'] for x in audit))
for group in [comp,comp[:3],comp[3:]]:
 print([a['signed_gap'] for a in group],statistics.mean(a['absolute_gap'] for a in group))
