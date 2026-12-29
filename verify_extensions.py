from pathlib import Path
import hashlib,csv
root=Path(__file__).resolve().parent
def check(ok,label):
    if not ok:raise SystemExit('Failed '+label)
def rows(p):
    with (root/'results'/p).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
lines=(root/'SHA256SUMS.txt').read_text().splitlines()
for line in lines:
    h,p=line.split('  ',1)
    check(hashlib.sha256((root/p).read_bytes()).hexdigest()==h,p)
a=rows('14A/rolling.csv')
b=rows('14B/league_transfer.csv')
for data,n,total in [(a,5,3565),(b,4,473)]:
    check(int(data[n]['n'])==total,'cohort')
    for k in ['n','affected','switches']:
        check(sum(int(r[k]) for r in data[:n])==int(data[n][k]),k)
c=rows('15B/audit_22.csv')
t=rows('15C/terminal_matches.csv')
cases={r['match_id']:r for r in c if r['classification'].startswith('terminal')}
check(len(c)==22 and len(cases)==len(t)==12 and set(cases)=={r['id'] for r in t},'terminal IDs')
for r in t:
    check(int(r['recorded_par'])==int(cases[r['id']]['derived_terminal_par']),'par')
    check(int(r['public_par'])-int(r['recorded_par'])==int(r['gap']),'gap')
main=[r for r in t if r['evidence']=='R']
check(len(main)==8 and sum(abs(int(r['gap'])) for r in main)==62,'primary gaps')
check([r['id'] for r in t if r['changed']=='True']==['1552917'],'switch')
print('Passed',len(lines),'file hashes and selected result checks.')
