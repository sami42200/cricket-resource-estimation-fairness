"""Run as a script or paste into one Kaggle cell. No original model inputs needed.
Numbers transcribed from reported Part 16E sections B, G, L and Parts 13A, 14A, 14B.
The CSV is an export of these plotting inputs. No resampling or model fitting.
"""
from pathlib import Path
import csv
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
try:
    from tqdm.auto import tqdm
except ImportError:
    def tqdm(seq,desc='',**kw):
        for i,item in enumerate(seq):
            print(desc,i+1,'/',len(seq))
            yield item
from matplotlib.lines import Line2D
out=Path(__file__).resolve().parent if '__file__' in globals() else Path.cwd()
out.mkdir(exist_ok=True,parents=True)
mpl.rcParams.update({'font.size':9,'font.family':'DejaVu Sans','pdf.fonttype':42,
 'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,
 'axes.edgecolor':'#687782','text.color':'#172f40','xtick.color':'#263947','ytick.color':'#172f40'})
blue='#006777'
red='#ab4226'
grey='#6a7884'
# Gain, lower and upper limits, then excess observed loss and limits
r1=[
('Equal wickets',.018034,-.678093,.714161,1.591133,-1.455760,4.638027),
('Within one',.520853,-.060715,1.102421,1.877257,.334972,3.419541),
('Within two',.936873,.417726,1.456020,1.950966,.656517,3.245415),
('Within three',1.245709,.658444,1.832973,1.979950,.860961,3.098939),
('All matched',1.230224,.612552,1.847896,1.996730,.972529,3.020931)]
# Changed checkpoint counts by actual loss direction
r2=[('Away from both',51,3,135),('Towards both',42,0,36),('Models disagree',15,0,28)]
# H4 minus Public, lower and upper limits
r3=[('2022',-.166930,-.540844,.206984),('2023',-.022717,-.151809,.106375),
('2024',-.102983,-.436533,.230568),('2025',-.087720,-.308996,.133556),
('2026',.100559,-.343848,.544967),('Pooled',-.055870,-.204284,.092543),
('BBL',.925926,-.791246,2.760943),('IPL',-.275081,-1.254045,.663430),
('WBBL',.114379,-.964052,1.192810),('WPL',-.454545,-2.222222,1.186869),
('Equal leagues',.077670,-.628025,.787550)]
assert sum(sum(x[1:]) for x in r2)==310
def forest(ax, rows, i, color, title, lim, ticks, labels=True):
    n=len(rows)
    ax.set(xlim=lim,ylim=(-.55,n-.45),xticks=ticks)
    ax.set_yticks(range(n),[r[0] if labels else '' for r in rows[::-1]])
    ax.tick_params(axis='y',length=0,pad=7)
    ax.axvline(0,color=grey,ls='--',lw=.9)
    ax.set_axisbelow(True)
    ax.grid(axis='x',color='#e2e7eb',lw=.6)
    ax.set_title(title,loc='left',weight='bold',fontsize=9.6,pad=10)
    for j,r in enumerate(rows[::-1]):
        x,lo,hi=r[i:i+3]
        assert lo<=x<=hi
        if j==0: ax.axhspan(-.43,.43,color='#e9eff3',zorder=-2)
        ax.errorbar(x,j,xerr=[[x-lo],[hi-x]],fmt='D' if j==0 else 'o',
                    color=color,ms=5,capsize=3,lw=1.45)
for k in tqdm([1,2,3],desc='Rendering publication figures'):
    if k==1:
        f,ax=plt.subplots(1,2,figsize=(7.05,3.25))
        f.subplots_adjust(left=.199,right=.968,wspace=.17,top=.84,bottom=.2)
        forest(ax[0],r1,1,blue,'A   Forecast gain (runs)',(-1,2.1),[-1,0,1,2])
        forest(ax[1],r1,4,red,'B   Excess loss (points)',(-2,5.1),[-2,0,2,4],False)
        ax[0].set_xlabel('Public RMSE − H2 RMSE')
        ax[1].set_xlabel('H2 loss − public loss')
        rows=r1
        header='sample,gain,low_gain,high_gain,excess_loss,low_loss,high_loss'
    elif k==2:
        f,ax=plt.subplots(figsize=(7.05,3.0))
        f.subplots_adjust(left=.24,right=.968,bottom=.22,top=.79)
        ax.set(xlim=(0,210),ylim=(-.6,2.6),xticks=[0,50,100,150,200])
        ax.set_yticks([2,1,0],[r[0] for r in r2])
        ax.tick_params(axis='y',length=0,pad=8)
        for y,r in zip([2,1,0],r2):
            offset=0
            for v,col,hatch in zip(r[1:],[blue,grey,red],['','xx','///']):
                if v:
                    ax.barh(y,v,left=offset,color=col,hatch=hatch,edgecolor='white',lw=.4,height=.55)
                    if v>=10: ax.text(offset+v/2,y,str(v),ha='center',va='center',color='white',weight='bold',bbox=dict(fc=col,ec='none',pad=.8))
                offset+=v
            ax.text(offset+3,y,str(offset),va='center',weight='bold')
        ax.set_xlabel('Changed checkpoints')
        ax.legend(['Lower loss','Same loss','Higher loss'],ncol=3,frameon=False,loc='lower left',bbox_to_anchor=(-.04,1.015))
        ax.set_axisbelow(True)
        ax.grid(axis='x',color='#e2e7eb')
        rows=r2
        header='movement,improved,neutral,worsened'
    else:
        f,ax=plt.subplots(1,2,figsize=(7.05,3.55))
        f.subplots_adjust(left=.105,right=.975,wspace=.62,top=.83,bottom=.19)
        forest(ax[0],r3[:6],1,blue,'A   Annual updates',(-.62,.62),[-.5,0,.5])
        forest(ax[1],r3[6:],1,grey,'B   Fixed rule in leagues',(-3,3),[-3,0,3])
        for a in ax: a.set_xlabel('H4 loss − public loss (points)')
        rows=r3
        header='sample,loss_difference,low,high'
    with open(out/f'Figure{k}_data.csv','w',newline='',encoding='utf-8') as h:
        writer=csv.writer(h)
        writer.writerow(header.split(','))
        writer.writerows(rows)
    for fmt in tqdm(['pdf','tif'],desc=f'Figure {k}',leave=False):
        kw={'dpi':1200,'pil_kwargs':{'compression':'tiff_lzw'}} if fmt=='tif' else {}
        f.savefig(out/f'Figure{k}.{fmt}',facecolor='white',**kw)
    plt.close(f)
print('Figures and source tables written to',out)

