"""Render vector figures from completed quantitative tables. Requires matplotlib."""
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import colors
from matplotlib.lines import Line2D

from common import ROOT
from quantitative import MODELS, SPLITS, TABLES

FIGS=ROOT/"analysis/figures"
NAVY="#193654"
PALETTE=("#617489","#26788A","#97743F","#963F58")
DISPLAY={"Traditional":"MaxEnt + SVM","PURE":"PURE","PL-Marker":"PL-Marker","HGERE":"HGERE"}
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9,"axes.labelcolor":NAVY,
    "axes.titlecolor":NAVY,"text.color":NAVY,"xtick.color":NAVY,"ytick.color":NAVY,
    "axes.spines.right":False,"axes.spines.top":False,"pdf.fonttype":42})

def read(name):
    with (TABLES/f"{name}.csv").open(encoding="utf-8",newline="") as f:
        return list(csv.DictReader(f))

def store(fig,name):
    fig.savefig(FIGS/f"{name}.pdf",bbox_inches="tight",pad_inches=.08)
    fig.savefig(FIGS/f"{name}.png",dpi=180,bbox_inches="tight",pad_inches=.08)
    plt.close(fig)

def corpus():
    rows=read("eda_distributions")
    fig,axes=plt.subplots(1,2,figsize=(8.3,3.35),layout="constrained",sharex=True)
    for ax,(family,title) in zip(axes,(("entity_label","Thực thể"),("relation_label","Quan hệ"))):
        bins={(r["value"],r["split"]):float(r["percent"]) for r in rows if r["dimension"]==family}
        labels=sorted({label for label,_ in bins},key=lambda label:-bins[label,"train"])
        y=np.arange(len(labels))
        for dx,split,marker,color in zip((-.18,0,.18),SPLITS,("o","s","^"),("#214F75","#CB8840","#1D8573")):
            ax.scatter([bins[label,split] for label in labels],y+dx,s=27,marker=marker,color=color,label=split,zorder=3)
        ax.set(yticks=y,yticklabels=labels,xlim=(-1,62),xlabel="Tỷ lệ trong từng tập (%)")
        ax.invert_yaxis()
        ax.grid(axis="x",linewidth=.5,alpha=.35)
        ax.set_title(title,loc="left",fontweight="bold")
    axes[1].legend(frameon=False,loc="lower right",title="Tập dữ liệu")
    store(fig,"eda_labels")

def heatmaps():
    rows=read("quant_slice_summary")
    fig,axes=plt.subplots(1,2,figsize=(8.7,3.65),layout="constrained")
    cmap=colors.LinearSegmentedColormap.from_list("blue",["#F1F4F4","#87B7B6","#18677B","#112F4F"])
    for ax,task,title in zip(axes,("NER","Rel+"),("NER","Rel+")):
        data={(r["value"],r["model"]):(float(r["F1_mean"]),int(float(r["gold_mean"])))
            for r in rows if r["task"]==task and r["dimension"]=="label"}
        labels=sorted({label for label,_ in data},key=lambda l:-data[l,MODELS[0]][1])
        arr=np.array([[data[label,m][0] for m in MODELS] for label in labels])
        ax.imshow(arr,vmin=0,vmax=85,cmap=cmap,aspect="auto")
        ax.set(xticks=range(4),yticks=range(len(labels)),
            yticklabels=[f"{l} ({data[l,MODELS[0]][1]})" for l in labels])
        ax.set_xticklabels([DISPLAY[m] for m in MODELS],rotation=28,ha="right")
        ax.set_title(title,loc="left",fontweight="bold")
        for i,j in np.ndindex(arr.shape):
            ax.text(j,i,f"{arr[i,j]:.1f}".replace(".",","),ha="center",va="center",fontsize=8,color="white" if arr[i,j]>=42 else "#102C40")
        ax.tick_params(axis="both",length=0)
    store(fig,"quant_label_f1")

def candidates():
    rows=read("quant_stages")
    target=next(r for r in rows if (r["model"],r["seed"],r["split"],r["stage"])==("HGERE","46","test","pruner_filtered"))
    raw=next(r for r in rows if (r["model"],r["seed"],r["split"],r["stage"])==("HGERE","46","test","pruner_raw"))
    names=["Toàn bộ span ≤12","Trước lọc chồng lấn","Sau lọc chồng lấn"]
    fig,axes=plt.subplots(1,2,figsize=(8.0,2.55),layout="constrained")
    for ax,ts,title in zip(axes,((int(target["all_spans"]),int(raw["kept"]),int(target["kept"])),
              (int(target["all_directed_pairs"]),int(raw["kept_directed_pairs"]),int(target["kept_directed_pairs"]))),
              ("Span","Cặp có hướng")):
        # Horizontal dots on a log axis avoid giving the impression that the
        # visible *length of a bar* represents the raw count on a log scale.
        ax.scatter(ts,range(3),s=45,color=("#8395A5","#CC9A5C","#1C7585"),zorder=3)
        ax.set(xscale="log",yticks=range(3),yticklabels=names,ylim=(2.5,-.5),xlabel="Số lượng (thang log)")
        ax.set_xlim(min(ts)*.5,max(ts)*4)
        ax.grid(axis="x",linewidth=.5,alpha=.4)
        for i,n in enumerate(ts):
            ax.annotate(f"{n:,}".replace(",","."),(n,i),xytext=(0,9),textcoords="offset points",ha="center",fontsize=8)
        ax.set_title(title,loc="left",fontweight="bold")
    store(fig,"quant_candidate_flow")

def bootstrap():
    rows=read("quant_document_bootstrap")
    fig,ax=plt.subplots(figsize=(8.0,2.8),layout="constrained")
    pairs=(("PURE","PL-Marker"),("PL-Marker","HGERE"),("PURE","HGERE"))
    for i,(a,b) in enumerate(pairs):
        for offset,color,t in zip((-.22,0,.22),PALETTE[1:],("NER","Rel","Rel+")):
            r=next(r for r in rows if r["model_A"]==a and r["model_B"]==b and r["task"]==t)
            val=float(r["delta_B_minus_A"])
            lo,hi=float(r["low_95_percentile"]),float(r["high_95_percentile"])
            ax.errorbar(val,i+offset,xerr=[[val-lo],[hi-val]],fmt="o",ms=4,capsize=2,color=color)
    ax.axvline(0,ls="--",lw=.8,color="#6D7882")
    ax.set(yticks=range(len(pairs)),yticklabels=[f"{b} − {a}" for a,b in pairs],
        ylim=(2.55,-.55),xlim=(-2.5,7),xlabel="Chênh lệch micro-F1 (điểm phần trăm)")
    ax.legend(handles=[Line2D([],[],color=c,marker="o",label=t) for t,c in zip(("NER","Rel","Rel+"),PALETTE[1:])],
        ncol=3,loc="lower right",frameon=False)
    ax.grid(axis="x",lw=.5,alpha=.4)
    store(fig,"quant_bootstrap")

if __name__=="__main__":
    FIGS.mkdir(parents=True,exist_ok=True)
    corpus()
    heatmaps()
    candidates()
    bootstrap()
