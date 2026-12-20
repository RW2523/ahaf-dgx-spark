import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt, matplotlib.ticker
from matplotlib.patches import Patch
from pathlib import Path
R=str(Path(__file__).resolve().parent)+"/"
import json
orc=json.load(open(R+"results.json"))["oracle_fast_share_by_phase"]
A=np.load(R+"trace_adaptive.npz"); S=np.load(R+"trace_static.npz")
y=A["y"]; T=len(y)
plt.rcParams.update({"font.family":"serif","font.serif":["DejaVu Serif"],"font.size":8,"axes.linewidth":0.6,
    "axes.spines.top":False,"axes.spines.right":False,"xtick.major.width":0.6,"ytick.major.width":0.6})
BLUE,ORANGE,GRAY,INK="#257de0","#f47230","#8a8a8a","#333333"
def roll_share(f,w=1000):
    c=np.cumsum(np.r_[0,f.astype(float)]); x=np.arange(w,T+1); return x,(c[w:]-c[:-w])/w
def roll_resid(f,w=300):
    idx=np.nonzero(f)[0]; yy=y[idx]; c=np.cumsum(np.r_[0,yy])
    if len(idx)<w: return np.array([]),np.array([])
    return idx[w-1:], (c[w:]-c[:-w])/w
fig,(a1,a2,a3)=plt.subplots(3,1,figsize=(3.5,4.1),sharex=True,gridspec_kw={"height_ratios":[3,3,0.55],"hspace":0.18})
for ax in (a1,a2):
    for t in (8000,14000): ax.axvline(t,color=GRAY,lw=0.6,ls=":")
    ax.grid(axis="y",color="#e6e6e6",lw=0.5)
x,v=roll_share(A["fast"]); a1.plot(x,v,color=BLUE,lw=1.4,label="Adaptive selector")
x,v=roll_share(S["fast"]); a1.plot(x,v,color=ORANGE,lw=1.4,ls="--",label="Fixed detector")
for (s,e),o in zip([(0,8000),(8000,14000),(14000,T)],orc): a1.hlines(o,s,e,color=INK,lw=0.8,ls=(0,(1,1.5)))
a1.text(150,orc[0]+0.02,"Oracle",fontsize=7,color=INK)
a1.set_ylabel("Fast-path share"); a1.set_ylim(0,0.9)
a1.text(8150,0.83,"A degrades",fontsize=7,color=INK); a1.text(14150,0.83,"E added",fontsize=7,color=INK)
x,v=roll_resid(A["fast"]); a2.plot(x,v*100,color=BLUE,lw=1.4)
x,v=roll_resid(S["fast"]); a2.plot(x,v*100,color=ORANGE,lw=1.4,ls="--")
a2.axhline(5,color=INK,lw=0.8); a2.text(150,5.6,"Target 5%",fontsize=7,color=INK)
a2.set_ylabel("Halluc. among\nfast releases (%)"); a2.set_ylim(0,18)
h=[plt.Line2D([],[],color=BLUE,lw=1.4,label="Adaptive selector"),plt.Line2D([],[],color=ORANGE,lw=1.4,ls="--",label="Fixed detector")]
a2.legend(handles=h,loc="upper left",fontsize=7,frameon=False)
ch=A["champ"]; cols={"A":"#257de0","B":"#00b894","E":"#6c5ce7","C":"#b2bec3","None":"#ffffff"}
start=0
for t in range(1,T+1):
    if t==T or ch[t]!=ch[start]:
        c=str(ch[start]); a3.axvspan(start,t,color=cols.get(c,"#ddd"),lw=0, hatch=None if c!="None" else "////",ec="#bbbbbb" if c=="None" else None)
        start=t
a3.set_yticks([]); a3.spines["left"].set_visible(False); a3.set_ylabel("Champion",rotation=0,ha="right",va="center")
a3.set_xlabel("Request"); a3.set_xlim(0,T)
a3.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v,p: "0" if v==0 else f"{v/1000:g}k"))
a3.legend(handles=[Patch(color=cols[k],label=k) for k in "ABCE"]+[Patch(facecolor="white",hatch="////",edgecolor="#bbbbbb",label="Closed")],
          loc="upper center",bbox_to_anchor=(0.5,-1.6),ncol=5,fontsize=7,frameon=False,handlelength=1.2)
fig.savefig(R+"fig14.png",dpi=600,bbox_inches="tight"); fig.savefig(R+"fig14.pdf",bbox_inches="tight")
