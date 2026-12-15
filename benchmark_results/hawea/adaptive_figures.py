"""Compare the original two-step hybrid and its continuation on matched draws."""

import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from adaptive_centre import OUT
from figures import BLUE, DARK, ORANGE, SLATE, TEAL, name, plt
from joint_run import SITES
from twin_figures import dates, style, title

COLOURS = {"14": BLUE, "34": ORANGE, "both": TEAL}
LABELS = {"14": "Draw 14", "34": "Draw 34", "both": "Equal mix"}


def finish(fig, file):
    fig.savefig(OUT / (file + ".png"), dpi=160, facecolor="white",
                bbox_inches="tight", pad_inches=.2)
    plt.close(fig)


def progression():
    tab = pd.read_csv(OUT / "progress.csv")
    m = pd.read_csv(OUT / "members.csv")
    fig, axes = plt.subplots(1,3,figsize=(12,4.9))
    fig.subplots_adjust(left=.065,right=.985,top=.70,bottom=.21,wspace=.29)
    title(fig,"Hāwea   /   What changed after two trials?",
          "All members start from the previous hybrid fit. Rejected trials leave the previous parameters in place.",.88)
    cols = [("median_randomised_loss","Median perturbed loss"),
            ("median_phi","Median data objective, φ"),
            ("rms_prior_radius","Parameter spread in prior units")]
    for ax,(key,text) in zip(axes,cols,strict=True):
        style(ax)
        ax.set_title(text,fontsize=10.5)
        ax.set_xlabel("Extra nonlinear trials",fontsize=9)
        for draw in ("14","34"):
            a=tab[tab.group==draw]
            ax.plot(a.extra,a[key],"-o",color=COLOURS[draw],lw=2.1,ms=4,label=LABELS[draw])
        ax.set_xticks(a.extra)
        ax.ticklabel_format(useOffset=False,axis="y")
    axes[0].legend(loc="best",frameon=False,fontsize=9)
    fig.text(.045,.03,f"{m.accepted.sum()} of {m.attempts.sum()} extra trials improved the perturbed objective. The spread measures distance from each group's mean.",
             fontsize=9,color=SLATE)
    finish(fig,"steps")


def intervals():
    frame=pd.read_csv(OUT/"pumping_change.csv")
    fig,axes=plt.subplots(1,3,figsize=(12,5.3))
    fig.subplots_adjust(left=.09,right=.98,top=.69,bottom=.19,wspace=.25)
    title(fig,"Hāwea   /   Pumping effects before and after extra calibration",
          "Requested pumping rises by 20% in each matched scenario. Lines span the 10th to 90th percentiles across members.",.881)
    legend=[Line2D([],[],marker=marker,markerfacecolor=face,ms=6,color=DARK,lw=lw,label=label)
            for marker,face,lw,label in [("o","white",1.3,"Two trials"),("D",DARK,3.5,"Adaptive continuation")]]
    fig.legend(handles=legend,loc="upper left",bbox_to_anchor=(.037,.855),frameon=False,ncol=2,fontsize=9)
    metrics=[("mean_depletion_lps","Stream depletion","Annual mean (L/s)"),
             ("peak_h_g40_0367_mm","G40/0367","Peak weekly drawdown (mm)"),
             ("peak_h_g40_0415_mm","G40/0415","Peak weekly drawdown (mm)")]
    for j,(ax,(metric,heading,units)) in enumerate(zip(axes,metrics,strict=True)):
        style(ax,"x")
        ax.set_title(heading,fontsize=11)
        ax.set_xlabel(units,fontsize=9)
        tab=frame[(frame.metric==metric)&(frame.source=="inputs")].set_index("group")
        for i,(group,c) in enumerate(COLOURS.items()):
            rec=tab.loc[group]
            for k,method in enumerate(["old","new"]):
                y=2-i+.13-.26*k
                ax.plot([rec[method+"_q10"],rec[method+"_q90"]],[y,y],lw=3.5 if k else 1.3,
                        color=c,solid_capstyle="round")
                ax.scatter(rec[method+"_median"],y,s=37,marker="D" if k else "o",
                           fc=c if k else "white",edgecolor="white" if k else c,zorder=4,lw=1)
        ax.set_yticks([2,1,0],list(LABELS.values()) if j==0 else [""]*3)
        ax.set_ylim(-.44,2.44)
    fig.text(.045,.033,"Markers show medians. Both protocols use the same uncertain inputs and give the two starting fields equal weight in the mix.",color=SLATE,fontsize=9)
    finish(fig,"pumping")


def levels():
    frame=pd.read_csv(OUT/"weekly_heads.csv")
    frame=frame[frame.group=="both"]
    scores=pd.read_csv(OUT/"scores.csv")
    scores=scores[scores.group=="both"]
    fig,axes=plt.subplots(5,1,figsize=(10.6,9.7))
    fig.subplots_adjust(left=.10,right=.965,top=.819,bottom=.086,hspace=.63)
    title(fig,"Hāwea   /   How the adaptive predictions compare with later levels",
          "Weekly water levels in metres   ·   Equal mix of both starting fields   ·   52 weeks after calibration",.925)
    palette=[("residuals","#cfe7f1","Parameters, inputs and historical errors"),
             ("inputs","#76c1c2","Parameters and inputs")]
    from matplotlib.patches import Patch
    handles=[Line2D([],[],marker="o",color=DARK,ls="",ms=4,label="Observed"),
             Line2D([],[],color=TEAL,lw=1.8,label="Mean")]
    handles.extend(Patch(color=c,label=l) for _,c,l in reversed(palette))
    fig.legend(handles=handles,loc="upper left",bbox_to_anchor=(.04,.898),ncol=4,frameon=False,fontsize=9)
    for i,(ax,site) in enumerate(zip(axes,SITES,strict=True)):
        style(ax)
        x=np.arange(52)
        for mode,colour,_ in palette:
            a=frame[(frame.site==site)&(frame.source==mode)].sort_values("week_ending")
            ax.fill_between(x,a.low80.to_numpy(),a.high80.to_numpy(),lw=0,fc=colour)
        ax.plot(x,a["mean"],color=TEAL,lw=1.8)
        ax.scatter(x,a.measured,color=DARK,lw=0,s=14,zorder=5)
        dates(ax,i==4)
        ax.ticklabel_format(useOffset=False,axis="y")
        data=scores[(scores.site==site)&(scores.source=="residuals")].iloc[0]
        ax.set_title(f"{name(site)}     ·     {int(data.inside)} of {int(data.n)} observations inside the historical-error range",fontsize=9.5)
    fig.text(.045,.02,"Shading shows the central 80% ranges. Historic errors are centred separately at each bore, using the five-year calibration record.",color=SLATE,fontsize=9)
    finish(fig,"levels")


if __name__=="__main__":
    progression()
    intervals()
    levels()
