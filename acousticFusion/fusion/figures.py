"""Render frozen source tables. No waveform processing or model scoring occurs here."""
import csv
from datetime import date, datetime, timedelta
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import matplotlib.dates as mdates
from .storage import RESULTS,ROOT,load,save,file_hash
from .metadata import write_rows
from plan.audit_portia_blocks import PRIMARY,read_archives,recording_start
from .storage import DATA

NAVY,TEAL,RED,GRAY="#253C54","#007A74","#B74A26","#64717B"
COLORS={"train":NAVY,"validation":TEAL,"test":RED,"outside":"#A9B0B5"}
NAMES={"persistence":"Persistence","audio_flow":"Audio-only flow","ais_flow":"AIS-only flow",
       "direct":"Direct quantiles","student":"Student-t","fused_flow":"Fused flow",
       "unadjusted_flow":"Flow without adjustment","diffusion":"Diffusion"}
FIG=ROOT/"manuscript/figures"


def records(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def style():
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":8.5,"axes.labelsize":9,
                         "axes.spines.top":False,"axes.spines.right":False,"pdf.fonttype":42,
                         "svg.fonttype":"none","svg.hashsalt":"icasis-portia-valencia-v2","axes.labelcolor":NAVY,"text.color":NAVY,
                         "axes.edgecolor":GRAY,"xtick.color":GRAY,"ytick.color":GRAY})


def export(fig,name):
    FIG.mkdir(parents=True,exist_ok=True)
    for ext in ("pdf","svg","png"):
        fig.savefig(FIG/(name+"."+ext),dpi=300,bbox_inches="tight",pad_inches=.06,
                    metadata={"Creator":"ICASIS port acoustics study"} if ext in ("pdf","svg") else {})
        if ext=="svg":
            path=FIG/(name+".svg")
            path.write_text("\n".join(line.rstrip() for line in path.read_text().splitlines())+"\n")
    plt.close(fig)


def support(rows,cleaned=None):
    fig,(a,b)=plt.subplots(2,1,figsize=(6.3,2.7),sharex=True,layout="constrained",height_ratios=[2.3,1])
    for row in rows:
        d=date.fromisoformat(row["day"]); part=row["partition"]; color=COLORS[part]
        a.bar(d,int(row["targets"]),width=.78,color=color,alpha=.85)
        b.scatter(d,int(row["blocks"]),s=16,c=color,marker={"train":"o","validation":"s","test":"D","outside":"x"}[part])
        if cleaned is not None:
            n=cleaned.get(row["day"],{})
            a.plot(d,n.get("kept_targets",0),marker="_",markersize=8,color="black",markeredgewidth=1.7)
            b.plot(d,n.get("kept_blocks",0),marker="_",markersize=8,color="black",markeredgewidth=1.3)
        if int(row["targets"])==0:
            a.plot(d,0,marker="x",color=GRAY,markersize=4)
    a.set_ylabel("Target clips"); b.set_ylabel("Blocks"); b.set_xlabel("Recording date in 2025 (UTC)")
    for axis in (a,b):
        axis.grid(axis="y",alpha=.18); axis.set_axisbelow(True)
    b.xaxis.set_major_locator(mdates.DayLocator(interval=4)); b.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    handles=[Line2D([],[],color=COLORS[p],marker=m,linestyle="none",label=lab) for p,m,lab in
             (("train","o","Training"),("validation","s","Validation"),("test","D","Held out"),("outside","x","Zero eligible blocks"))]
    if cleaned: handles.append(Line2D([],[],color="black",marker="_",linestyle="none",label="After waveform checks"))
    a.legend(handles=handles,ncol=len(handles),frameon=False,loc="upper right",fontsize=7.3)
    export(fig,"support" if cleaned is None else "support-after-qc")


def example(rows,name):
    fig,(a,b)=plt.subplots(2,1,figsize=(6.3,2.25),sharex=True,layout="constrained",height_ratios=[1,1.2])
    for axis in (a,b): axis.axvspan(4,5,color="#E9EDF0")
    role_y={"retained earlier":1,"hidden earlier":1,"selected target":0,"other later":0}
    for row in rows:
        t=float(row["seconds"])/60; stop=t+float(row["duration"])/60
        role=row["role"]; color={"retained earlier":TEAL,"hidden earlier":"#93A0AB","selected target":RED,"other later":NAVY}[role]
        a.plot([t,stop],[role_y[role]]*2,color=color,lw=5,solid_capstyle="butt")
        b.scatter(t,int(float(row["vessels"])),s=26 if role in ("selected target","retained earlier") else 15,
                  facecolor=color,edgecolor="none",marker="D" if role=="selected target" else "o")
    a.text(4.5,.52,"Guard",ha="center",va="center",fontsize=8)
    a.set_yticks([0,1],["Later","Earlier"]); a.set_ylim(-.45,1.6)
    b.set_ylabel("AIS vessels"); b.set_ylim(0,max(int(float(r["vessels"])) for r in rows)+1)
    b.set_xlim(0,10); b.set_xticks(range(11)); b.set_xlabel("Minutes from block start")
    b.grid(axis="y",alpha=.16)
    a.legend(handles=[Line2D([],[],lw=4,color=TEAL,label="One retained audio clip"),
                      Line2D([],[],lw=4,color=RED,label="Example target")],frameon=False,ncol=2,loc="upper center",bbox_to_anchor=(.5,1.48))
    export(fig,name)


def metadata_figures():
    style()
    support(records(RESULTS/"audit/dates.csv"))
    example(records(RESULTS/"audit/example.csv"),"example-candidate")


def render_results():
    import numpy as np
    style()
    cohort=load(RESULTS/"cohort/frozen.json")
    out=RESULTS/"studies"/load(RESULTS/"current.json")["study"]
    gains=load(out/"gains.json"); field=load(out/"contour.json")
    fig,(a,b)=plt.subplots(1,2,figsize=(6.5,3.0),layout="constrained")
    for idx,day in enumerate(gains["G1"]["daily"]):
        values=[gains[f"G{k}"]["daily"][day] for k in (1,2,4)]
        a.plot([1,2,4],values,marker=("o","s","^","D","v")[idx%5],lw=.85,ms=3,
               color=GRAY,alpha=.75,label=day[5:])
    a.plot([1,2,4],[gains[f"G{k}"]["mean"] for k in (1,2,4)],"o-",color=TEAL,lw=2,label="Equal-date mean")
    a.axhline(0,ls=":",c="black",lw=.8); a.set_xticks([1,2,4]); a.set_xlabel("Earlier recordings available")
    a.set_ylabel("Audio-only WIS minus fused WIS (dB)")
    a.legend(frameon=False,ncol=2,fontsize=6.8); a.set_title("A   Paired held-out dates",loc="left",fontsize=9)
    for den,lev,color,ls in zip(field["densities"],field["levels"],(NAVY,TEAL),("dashed","solid")):
        contours=b.contour(field["x"],field["y"],den,levels=lev,colors=[color],linestyles=ls,linewidths=.9)
        b.clabel(contours,fmt=dict(zip(lev,("95%","80%","50%"))),fontsize=6)
    for j,method in enumerate((b.axvline,b.axhline)): method(field["thresholds"][j],ls=":",color=GRAY,lw=.7)
    b.scatter(*field["point"],color=RED,marker="x",s=30)
    b.set_xlabel("63 Hz band (dB re full scale)"); b.set_ylabel("125 Hz band (dB re full scale)")
    b.set_title("B   One withheld recording",loc="left",fontsize=9)
    b.legend(handles=[Line2D([],[],ls="--",color=NAVY,label="Audio only"),Line2D([],[],color=TEAL,label="Fused"),
                      Line2D([],[],marker="x",ls="none",color=RED,label="Observed")],fontsize=6.8,frameon=False)
    export(fig,"main-result")
    support(records(RESULTS/"audit/dates.csv"),cohort["counts"])
    target=cohort["figure_target"]; block=next(b for b in cohort["blocks"] if target in b["target_ids"])
    pool,_=read_archives(DATA,False,[PRIMARY])
    zero=recording_start(block["context_ids"][0])//(600*10**9)*(600*10**9)
    chosen=block["context_ids"][cohort["orders"][block["block_start_utc"]]["17"][0]]
    ex=[{"seconds":(recording_start(n)-zero)/1e9,"duration":3,"vessels":pool[n][0][1]["n_vessels"],"id":n,
         "role":"retained earlier" if n==chosen else "hidden earlier" if n in block["context_ids"] else
                "selected target" if n==target else "other later"} for n in block["context_ids"]+block["target_ids"]]
    write_rows(out/"example.csv",ex); example(ex,"example-after-qc")
    fig,axes=plt.subplots(1,3,figsize=(7,2.4),layout="constrained")
    cal,rel=records(out/"calibration.csv"),records(out/"reliability.csv")
    for arm,color,marker in (("audio_flow",NAVY,"o"),("fused_flow",TEAL,"s")):
        for axis,band in zip(axes[:2],("63","125")):
            entries=[v for v in cal if v["arm"]==arm and v["band"]==band]
            x=[float(v["nominal"]) for v in entries]; obs=[float(v["coverage"]) for v in entries]
            axis.plot(x,obs,color=color,marker=marker,ms=3,label=NAMES[arm])
            for v,xx,yy in zip(entries,x,obs):
                axis.annotate(f'{float(v["width"]):.1f}',(xx,yy),xytext=(0,5 if arm=="audio_flow" else -9),
                              textcoords="offset points",fontsize=6,color=color)
            axis.set_title(band+" Hz",fontsize=9)
        bins=[v for v in rel if v["arm"]==arm and v["p"]!=""]
        for v in bins:
            x,y=float(v["p"]),float(v["observed"])
            axes[2].scatter(x,y,color=color,marker=marker,s=12)
            axes[2].annotate(v["count"],(x,y),xytext=(0,4 if arm=="audio_flow" else -8),
                             textcoords="offset points",fontsize=5,color=color)
    for axis in axes:
        axis.plot([0,1],[0,1],":",color=GRAY,lw=.7);axis.set(xlim=(0,1.02),ylim=(0,1.05))
    axes[0].set_ylabel("Observed fraction");axes[0].set_xlabel("Nominal coverage");axes[1].set_xlabel("Nominal coverage")
    axes[2].set_xlabel("Forecast probability");axes[2].set_title("Joint event",fontsize=9)
    axes[0].legend(frameon=False,fontsize=6)
    export(fig,"calibration")
    table=records(out/"table.csv")
    gen=ROOT/"manuscript/generated";gen.mkdir(parents=True,exist_ok=True)
    lines=[r"\begin{tabular}{lrrrrrrr}\hline",r"Model & WIS$_1$ & WIS$_2$ & WIS$_4$ & $G_1$ & Cov. 63 & Cov. 125 & Brier\\ \hline"]
    for row in table:
        vals=[row[k] for k in ("wis1","wis2","wis4","gain1","coverage63","coverage125","brier")]
        lines.append(NAMES[row["arm"]]+" & "+" & ".join(f"{float(v):.3f}" for v in vals)+r" \\")
    (gen/"results-table.tex").write_text("\n".join(lines+[r"\hline\end{tabular}"])+"\n")
    g=gains["G1"]; interaction=gains["G1_minus_G4"]["mean"]
    macros={"GainOne":f'{g["mean"]:.3f}',"GainInt":f"{interaction:.3f}","HeldCount":str(cohort["targets"]["test"]),
            "TestDays":str(len(g["daily"])),"LowGain":f'{g["range"][0]:.3f}',"HighGain":f'{g["range"][1]:.3f}'}
    (gen/"measured.tex").write_text("\n".join(r"\newcommand{\%s}{%s}"%(k,v) for k,v in macros.items())+"\n")
    result=load(out/"decision.json")
    effect=g["mean"]
    claim=(f"At one earlier recording, adding traffic reduced WIS by {effect:.3f} dB."
           if effect>0 else f"At one earlier recording, adding traffic changed WIS by {-effect:+.3f} dB. "
           "The directional prediction of a reduction was unsupported on these dates.")
    text=[claim, f'The lowest observed one-clip WIS belonged to {NAMES[result["best_observed_one_clip_arm"]].lower()}.',
          f'Against the validation-selected {NAMES[result["validation_comparator"]].lower()}, the comparator-minus-flow WIS was '
          f'{result["comparator_minus_flow_wis"]:.3f} dB. The corresponding Brier difference was {result["comparator_minus_flow_brier"]:.3f}.',
          ("The fused flow met all four prespecified conditions for a consistent advantage on these dates."
           if result["consistent_flow_advantage"] else "The fused flow did not meet all four prespecified conditions for a consistent advantage on these dates."),
          f'Removing both traffic-adjustment terms changed WIS by {result["unadjusted_minus_adjusted_wis"]:+.3f} dB relative to the full flow.']
    for key,label in (("outage","Hiding the traffic feed"),("wrong_time","Shifting the traffic panel")):
        stats=result["paired_controls"].get(key)
        if stats:
            text.append(f'{label} changed the one-clip WIS by {stats["wis_change"]:+.3f} dB on {stats["targets"]} matched targets.')
    (gen/"finding-text.tex").write_text(" ".join(text)+"\n")
    tracked = [gen/name for name in ("results-table.tex","measured.tex","finding-text.tex")]
    tracked += [FIG/"main-result.pdf"]
    save(gen/"receipt.json",{"study":out.name,"cohort_sha256":file_hash(RESULTS/"cohort/frozen.json"),
         "table_sha256":file_hash(out/"table.csv"),"files":{str(p.relative_to(ROOT)):file_hash(p) for p in tracked}})
