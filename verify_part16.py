"""Re-extract selected printed tables in memory. No fitting or network access."""
import argparse
import csv
import io
from pathlib import Path

ROOT = Path(__file__).resolve().parent
# Header line (one-based), printed data rows, table name
TABLES = {
    "A": [(63,7,"switches"), (75,12,"public_distance"), (109,10,"cumulative_distance"), (141,9,"competition")],
    "B": [(59,5,"cohorts"), (197,15,"probability_performance"), (240,28,"later_local_performance"), (323,3,"ties")],
    "C": [(65,12,"logistic_regret"), (87,12,"later_contrasts"), (109,12,"later_boundary"), (153,9,"stress_bounds"), (198,9,"later_competition")],
    "D": [(54,18,"scoring_levels"), (75,6,"decomposition"), (91,6,"coverage"), (127,6,"matched"), (153,8,"balanced_bootstrap"), (197,6,"H2_overs")],
    "E": [(312,15,"H2_restrictions"), (330,8,"paired_contrasts"), (341,9,"H2_exact_by_group"), (353,12,"H2_overlap"), (368,8,"specification_ranges"), (379,8,"full_dyadic"), (439,11,"H2_direction")]
}

def check(ok, name):
    if not ok:
        raise ValueError(name)

def extract():
    for key, specs in TABLES.items():
        lines = (ROOT / 'records' / ('16'+key+'.txt')).read_text(encoding='utf-8-sig').splitlines()
        for line, n, label in specs:
            rows = [x.split() for x in lines[line-1:line+n]]
            check(len(rows)==n+1 and all(len(row)==len(rows[0]) for row in rows), label)
            out = io.StringIO()
            csv.writer(out,lineterminator='\n').writerows(rows)
            yield '16'+key+'_'+label+'.csv',out.getvalue().encode('utf-8')

def read(path):
    with (ROOT/path).open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))

def verify():
    data = {}
    for name, content in extract():
        path = ROOT/'results'/'16'/name
        check(path.read_bytes()==content, name)
        data[name[:-4]]=read(path)
    a = data['16A_switches']
    for row in a:
        check(int(row['switches'])==sum(int(row[x]) for x in ('improved','worsened','neutral_switches')), 'switch totals')
    h2 = next(x for x in a if x['candidate']=='H2' and x['reference']=='Public')
    for row in data['16D_coverage']:
        check(int(row['eligible_chase_checkpoints'])==int(row['matched_checkpoints'])+int(row['unmatched_checkpoints']), 'coverage')
    f1 = read('figures/Figure1_data.csv')
    f2 = read('figures/Figure2_data.csv')
    f3 = read('figures/Figure3_data.csv')
    check([len(f1),len(f2),len(f3)]==[5,3,11],'figure rows')
    for j, sample in enumerate(['exact_wickets','within_1_wicket','within_2_wickets','within_3_wickets','all_matched']):
        for m, field in [('matched_scale_rmse_gain','gain'),('observed_delta','excess_loss')]:
            if j<4:
                r=next(x for x in data['16E_H2_restrictions'] if x['sample']==sample and x['metric']==m)
                cols=('estimate','dyadic_low','dyadic_high')
            else:
                r=next(x for x in data['16E_full_dyadic'] if x['rule']=='H2' and x['metric']==m)
                cols=('estimate','low','high')
            check([float(r[c]) for c in cols]==[float(f1[j][(prefix+field).replace("_excess_loss","_loss")]) for prefix in ('','low_','high_')], sample)
    for r,z in zip(data['16E_H2_direction'][:3],f2):
        b,w,n = map(int,[r['observed_better'],r['observed_worse'],r['category_switches']])
        check([b,n-b-w,w]==[int(z[c]) for c in ('improved','neutral','worsened')],'direction')
    for c,k in [('improved','improved'),('neutral','neutral_switches'),('worsened','worsened')]:
        check(sum(int(z[c]) for z in f2)==int(h2[k]),c)
    for x,y in zip(read('results/14A/rolling.csv')[:6]+read('results/14B/league_transfer.csv')[:5],f3):
        check([float(x[k]) for k in ('delta','low','high')]==[float(y[k]) for k in ('loss_difference','low','high')],'transfer')
    print('Verified',len(data),'printed tables, switch totals, coverage and three figure datasets.')

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--export',type=Path,help='Extract CSVs to a new directory instead of checking the snapshot.')
    args=parser.parse_args()
    if args.export:
        args.export.mkdir(parents=True,exist_ok=False)
        for name,content in extract():
            (args.export/name).write_bytes(content)
    else:
        verify()


