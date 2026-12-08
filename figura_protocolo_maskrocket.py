from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

out = Path('resultados/19_figuras/metodo')
out.mkdir(parents=True, exist_ok=True)
fig, ax = plt.subplots(figsize=(9, 5.6))
ax.set(xlim=(0, 10), ylim=(0, 7.2))
ax.axis('off')

def box(x,y,w,h,title,body,fc):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.05,rounding_size=0.10',fc=fc,ec='#334155',lw=1))
    ax.text(x+w/2,y+h*.73,title,ha='center',va='center',fontsize=10,weight='bold')
    ax.text(x+w/2,y+h*.33,body,ha='center',va='center',fontsize=9,linespacing=1.35)

def arrow(x,y,X,Y):
    ax.annotate('',xy=(X,Y),xytext=(x,y),arrowprops=dict(arrowstyle='-|>',lw=1.25,color='#475569',shrinkA=2,shrinkB=2))

box(2.8,6.05,4.4,.92,'UCR112 benchmark','112 univariate datasets','#f1f5f9')
ax.plot([2.65,7.35],[5.72,5.72],color='#475569',lw=1.1)
arrow(5,6.05,5,5.72); arrow(2.65,5.72,2.65,5.40); arrow(7.35,5.72,7.35,5.40)
box(.35,4.25,4.6,1.15,'Development: 24 datasets','Official TRAIN only\nStratified five-fold validation','#e0f2fe')
box(5.05,4.25,4.6,1.15,'Confirmation: 88 datasets','Official TRAIN: 42,973 series\nOfficial TEST: 103,245 series','#dcfce7')
arrow(2.65,4.25,2.65,3.90); arrow(7.35,4.25,7.35,3.90)
box(.35,2.72,4.6,1.18,'Method development','Imputation and pooling ablations\nCandidate and protocol freeze','#e0f2fe')
box(5.05,2.72,4.6,1.18,'Frozen evaluation','Clean training; masked TEST\n4 mechanisms × 3 rates × 5 replicates','#dcfce7')
arrow(4.95,3.31,5.05,3.31)
arrow(2.65,2.72,2.65,2.28); arrow(7.35,2.72,7.35,2.28)
box(.35,1.08,4.6,1.20,'Computational efficiency','24 development datasets;\nmatched DTW subset: 8 datasets','#f1f5f9')
box(5.05,1.08,4.6,1.20,'Confirmatory performance','8 main methods; DTW subset: 2\nPaired and family-aware statistics','#f1f5f9')
ax.text(5,.55,'Dataset families kept within a single partition; no confirmatory tuning.',ha='center',fontsize=9,color='#334155')
fig.tight_layout(pad=.35)
for ext in ['png','svg']:
    fig.savefig(out/f'fig_method03_experimental_protocol.{ext}',dpi=300,bbox_inches='tight')
plt.close(fig)
print(out.resolve())
