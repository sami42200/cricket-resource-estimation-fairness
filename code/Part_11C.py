# PART 11C | Public curve at matched scoring levels
from pathlib import Path
from math import sqrt
from itertools import product
import csv, shutil, zipfile, io

base = Path('/kaggle/working') if Path('/kaggle/working').exists() else Path.cwd()
out = base/'Part_11C'
out.mkdir(exist_ok=True)
# Part 9E: pooled level, fixed level, group level, pooled/fixed bias,
# pooled/fixed RMSE, H1 RMSE, H2 RMSE
inputs = {
 ('T20','women'):(142.00276497695853,145,120.59269662921348,9.22882,10.79471,28.91818,29.61021,25.97050,26.05191),
 ('T20','men'):(142.00276497695853,145,152.45816186556928,-2.43248,-.86523,33.78214,33.70015,32.38163,32.55702),
 ('ODI','women'):(243.95484790874525,245,217.54952076677316,3.66256,4.23241,41.24100,41.29313,42.38813,42.62790),
 ('ODI','men'):(243.95484790874525,245,248.56951423785594,-2.60691,-2.03585,48.87264,48.84560,48.39662,48.34903)
}
eps = .0000051
rows = []
def save(name,records):
    with (out/name).open('w',newline='') as f:
        w = csv.DictWriter(f,fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)

for (fmt,sex),(a,b,c,u,v,r,s,h1,h2) in inputs.items():
    t = (c-a)/(b-a)
    k = (c-a)*(c-b)
    assert k>0 and b>a
    mu = (v-u)/(b-a)
    lo,hi = mu-2*eps/(b-a),mu+2*eps/(b-a)
    assert 0<lo<hi<1
    bias = u+t*(v-u)
    margin = eps*(abs(1-t)+abs(t))
    line = [(1-t)*(r+i)**2 + t*(s+j)**2
            for i,j in product([-eps,eps],repeat=2)]
    lower = sqrt(max(0,min(line)+k*lo**2))
    upper = sqrt(max(line)+k*hi)
    rows.append(dict(format=fmt,group=sex,public_pooled=r,
        public_matched_low=lower,public_matched_high=upper,
        H1=h1,H2=h2,bias_low=bias-margin,bias_high=bias+margin,
        mean_fraction=mu))
    print(f'{fmt} {sex}: matched public bias [{bias-margin:.5f}, {bias+margin:.5f}], RMSE [{lower:.5f}, {upper:.5f}], H1 {h1:.5f}, H2 {h2:.5f}')

balanced=[]
for fmt in ['T20','ODI']:
    pair=[x for x in rows if x['format']==fmt]
    def rms(key):
        return sqrt(sum(x[key]**2 for x in pair)/2)
    a,l,h=map(rms,['public_pooled','public_matched_low','public_matched_high'])
    print(f'\n{fmt} balanced: public pooled {a:.5f}, matched [{l:.5f}, {h:.5f}]')
    for name in ['H1','H2']:
        m=rms(name)
        d=dict(format=fmt,model=name,pooled_public=a,matched_public_low=l,
            matched_public_high=h,model_rmse=m,scale_gain_low=a-eps-h,
            scale_gain_high=a+eps-l,shape_gain_low=l-m-eps,shape_gain_high=h-m+eps)
        balanced.append(d)
        print(f"{name}: scale gain [{d['scale_gain_low']:.5f}, {d['scale_gain_high']:.5f}], matched curve gain [{d['shape_gain_low']:.5f}, {d['shape_gain_high']:.5f}]")
save('group_bounds.csv',rows)
save('balanced_contrasts.csv',balanced)

# Optional exact analysis, using only a saved Part 9E predictions file.
file='independent_forecast_predictions.parquet'
roots=[base,Path('/kaggle/input')] if str(base)=='/kaggle/working' else []
source=next((p for root in roots for p in root.rglob(file)),None)
if source is None:
    for root in roots:
        for z in root.rglob('REPLICATION_PAPER_2*.zip'):
            with zipfile.ZipFile(z) as arc:
                hit=next((n for n in arc.namelist() if n.split('/')[-1]==file),None)
                if hit:
                    source=io.BytesIO(arc.read(hit))
                    break
        if source is not None:
            break
if source is None:
    print('\nBounds only. No saved predictions found. No refitting.')
else:
    import pandas as pd
    import numpy as np
    df=pd.read_parquet(source)
    assert len(df)==22914 and df.match_id.nunique()==979
    results=[]
    for row in rows:
        fmt,sex=row['format'],row['group']
        a,b,c,*_=inputs[fmt,sex]
        g=df[(df['format']==fmt)&(df.gender=={'women':'female','men':'male'}[sex])]
        assert len(g)=={('ODI','women'):1989,('ODI','men'):5880,('T20','women'):6653,('T20','men'):8392}[fmt,sex]
        for model in ['Public_empirical','H1','H2']:
            fraction=g['pred_'+model]/(a if model=='Public_empirical' else c)
            assert fraction.between(-1e-7,1+1e-7).all()
            for policy,level in [('pooled',a),('matched',c)]:
                error=level*fraction-g.actual_remaining_runs
                metric=pd.DataFrame(dict(mse=error**2,mae=abs(error),bias=error)).groupby(g.match_id).mean()
                rmse=sqrt(metric.mse.mean())
                if model=='Public_empirical' and policy=='matched':
                    assert row['public_matched_low']<=rmse<=row['public_matched_high']
                elif (model=='Public_empirical')==(policy=='pooled'):
                    assert abs(rmse-row['public_pooled' if model=='Public_empirical' else model])<eps
                results.append(dict(format=fmt,group=sex,curve=model,scale=policy,
                     rmse=rmse,mae=metric.mae.mean(),bias=metric.bias.mean()))
    save('exact_six_combinations.csv',results)
    print(pd.DataFrame(results).round(5).to_string(index=False))
files=['group_bounds.csv','balanced_contrasts.csv']
if source is not None:
    files.append('exact_six_combinations.csv')
archive=base/'Part_11C.zip'
with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
    for name in files:
        z.write(out/name,name)
print(archive)
if 'get_ipython' in globals():
    from IPython.display import FileLink,display
    display(FileLink(str(archive)))
