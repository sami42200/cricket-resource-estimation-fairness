from pathlib import Path
from collections import defaultdict
import csv, math, shutil

root = Path('/kaggle/working') if Path('/kaggle/working').is_dir() else Path.cwd()
dest = root / 'Part_11B'
dest.mkdir(exist_ok=True)
# Part 9C: format, group, matches, stops, affected matches,
# changed stops, H2 better, H2 worse, H2 minus H1 loss (pp)
data = [
    ('T20','women',337,1698,19,21,6,15, .276954),
    ('T20','men',426,2112,36,40,21,19,-.203443),
    ('ODI','women',38,170,1,1,0,1,.219298),
    ('ODI','men',113,542,14,16,7,9,.029499)
]

def possible_counts(k, better, worse, ticks):
    # Each changed stop adds +/-50 or +/-100 before match averaging.
    # In units of 100/120 points, a match with J stops contributes
    # (60/J) * signed half-error count. Track every attainable total.
    extra = better + worse - k
    options = {}
    for b in range(min(better,extra+1)+1):
        for w in range(min(worse,extra+1-b)+1):
            if b+w == 0:
                continue
            options[b,w] = {
                (60//j)*s for j in range(b+w,7)
                for s in range(w-2*b,2*w-b+1)
            }
    # Key: stops better/worse used, net better/worse matches.
    # Each set bit indexes a possible signed total, offset by 120 per match.
    states = {(0,0,0,0):1}
    for i in range(k):
        new = defaultdict(int)
        left = k-i-1
        for (u,v,g,h),mask in states.items():
            for (b,w),vals in options.items():
                if u+b>better or v+w>worse:
                    continue
                remain = better+worse-u-v-b-w
                if not left <= remain <= 6*left:
                    continue
                for t in vals:
                    new[u+b,v+w,g+(t<0),h+(t>0)] |= mask << (120+t)
        states = new
    return sorted((g,h,k-g-h) for (u,v,g,h),mask in states.items()
                  if (mask >> (120*k+ticks)) & 1)

def save(name,rows):
    with (dest/(name+'.csv')).open('w',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

summary, allocations, parts = [], [], []
group = {}
for fmt,sex,n,stops,k,changed,b,w,delta in data:
    assert b+w == changed and k<=changed<=6*k
    ticks = round(delta*n*1.2)
    d = ticks/(1.2*n)
    assert abs(d-delta)<0.00000051
    p = k/n
    c = d/p
    group[fmt,sex] = (p,c)
    pairs = possible_counts(k,b,w,ticks)
    assert pairs
    for g,h,z in pairs:
        allocations.append(dict(format=fmt,group=sex,better=g,worse=h,neutral=z))
    row = dict(format=fmt,group=sex,matches=n,affected=k,affected_pct=100*p,
               stops=stops,changed=changed,changed_pct=100*changed/stops,
               better_stops=b,worse_stops=w,overall_pp=d,affected_pp=c)
    for j,key in enumerate(['better','worse','neutral']):
        a = [x[j] for x in pairs]
        row[key+'_min'],row[key+'_max'] = min(a),max(a)
    summary.append(row)
    print(f'{fmt} {sex}: {k}/{n} affected ({100*p:.3f}%), {changed}/{stops} stops changed')
    print(f'  H2-H1 overall {d:+.6f} pp | among affected {c:+.4f} pp')
    print('  Possible match counts:', ' | '.join(
          f"{key} {row[key+'_min']}..{row[key+'_max']}"
          for key in ['better','worse','neutral']))

for fmt in ['T20','ODI']:
    p,x = group[fmt,'women']
    q,y = group[fmt,'men']
    total = p*x-q*y
    freq = (p-q)*(x+y)/2
    severity = (x-y)*(p+q)/2
    assert math.isclose(total,freq+severity,abs_tol=1e-10)
    parts.append(dict(format=fmt,unadjusted_pp=total,frequency_pp=freq,
                      conditional_loss_pp=severity,
                      frequency_at_mens_loss=(p-q)*y,
                      frequency_at_womens_loss=(p-q)*x))
    print(f'{fmt}: raw interaction {total:+.6f} = frequency {freq:+.6f} + conditional loss {severity:+.6f} pp')

save('match_summary',summary)
save('possible_counts_under_reduced_constraints',allocations)
save('interaction_decomposition',parts)
archive = shutil.make_archive(str(dest),'zip',dest)
print(archive)
if 'get_ipython' in globals():
    from IPython.display import display, FileLink
    display(FileLink(archive))
