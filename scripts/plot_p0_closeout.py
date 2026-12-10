"""Build P0+ publication figures from the archived inputs, preserving measured samples."""
from pathlib import Path
from tempfile import TemporaryDirectory
import fitz
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from plot_stage5_fig3 import METHODS

FIG = Path("figures")
RA = Path("experiments/routeA_supplement/results")
OOS = Path("experiments/oos_npj_v2/results_audit_fixes")
NEST = Path("experiments/nested100_v2/results")
COL = ["#245a79", "#bb5535", "#31856e", "#9b7428", "#717584", "#684d80"]
plt.rcParams.update({"font.family":"DejaVu Sans", "font.size":8, "axes.titlesize":9,
                     "axes.titleweight":"bold", "axes.spines.top":False, "axes.spines.right":False,
                     "legend.fontsize":6.5, "legend.frameon":False, "pdf.fonttype":42,
                     "svg.fonttype":"none", "axes.prop_cycle":plt.cycler(color=COL)})


def save(fig, stem):
    for ext in ("pdf","svg","png"):
        fig.savefig(FIG/f"{stem}.{ext}", dpi=600, facecolor="white")
    plt.close(fig)


def stack(pdfs, stem):
    with fitz.open() as doc:
        sizes = []
        for path in pdfs:
            with fitz.open(path) as src:
                rect = src[0].rect
                sizes.append(520 * rect.height / rect.width)
        page = doc.new_page(width=520,height=sum(sizes))
        top = 0
        for path, height in zip(pdfs,sizes):
            with fitz.open(path) as src:
                page.show_pdf_page(fitz.Rect(0,top,520,top+height),src,0)
            top += height
        doc.save(FIG/f"{stem}.pdf",deflate=True)
        page.get_pixmap(dpi=600).save(FIG/f"{stem}.png")
        (FIG/f"{stem}.svg").write_text(page.get_svg_image(text_as_path=True),"utf8")


def extended_panels(tmp):
    fig, ax = plt.subplots(figsize=(7.2,1.35),layout="constrained")
    ax.axis("off")
    ax.text(.01,.90,"d   A frozen Si atom still enters the energy of an active neighbour",weight="bold")
    for x, label in zip([.03,.38,.74],["Active C parameters\nchange during adaptation","C-centred energy depends\non the Si–C separation","Differentiating energy\nchanges the force on Si"]):
        ax.text(x,.44,label,va="center",bbox=dict(boxstyle="round,pad=.5",fc="#edf3f5",ec="#b3c6cb"))
    for x in [.30,.65]:
        ax.annotate("",xy=(x+.06,.44),xytext=(x,.44),arrowprops=dict(arrowstyle="->",color=COL[0]))
    fig.savefig(tmp/"path.pdf");plt.close(fig)
    stack([FIG/"Fig1_architecture_concept.pdf",tmp/"path.pdf"],"Fig1_parameter_partition")

    raw=pd.read_csv(RA/"option2_weight_and_drift_raw.csv")
    fig, axes=plt.subplots(1,2,figsize=(7.2,1.75),layout="constrained")
    for ax,system,group,methods,title in zip(axes,["cBN","ZrC"],["S9_small","MainSmall_p1a_multiseed"],
            [["DirectMask_SharedAnchor","DirectMask_DualAnchor_II"],["Tucker3D_SReg5e4","Tucker3D_SReg5e4_EReg2e4"]],
            ["e   c-BN · DirectMask · frozen B","f   ZrC · Tucker · frozen Zr"]):
        for j,(metric,label) in enumerate([("drift","Drift from base"),("pbe","Error vs PBE")]):
            values=[raw[(raw.group==group)&(raw.method==m)][f"{system}_{metric}_frozen"] for m in methods]
            ax.errorbar([0,1],[v.mean() for v in values],yerr=[v.std() for v in values],marker="o",capsize=3,color=COL[j],label=label)
        ax.set(xlim=(-.25,1.25),xticks=[0,1],xticklabels=["Shared","Dual II"],ylabel="meV/Å")
        ax.set_title(title,loc="left",fontsize=9.5);ax.legend(fontsize=7.2)
    fig.savefig(tmp/"reversal.pdf");plt.close(fig)
    from plot_stage5_fig2 import main as reference_panels
    reference_panels(output=tmp/"reference")
    paired = pd.read_csv(RA/"planB_10seed_raw.csv")
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 1.85), layout="constrained")
    for ax, crystal, title in zip(axes, ["BN", "SiC", "ZrC"], ["g   c-BN", "h   SiC", "i   ZrC"]):
        pairs = paired.pivot(index="seed", columns="method", values=f"{crystal}_pbe_all")
        for shared, dual in pairs[["Shared_anchor", "Dual_anchor_II"]].itertuples(index=False, name=None):
            ax.plot([0, 1], [shared, dual], "o-", color=COL[0] if dual < shared else COL[1],
                    alpha=.72, ms=2.8, lw=.85)
        if crystal == "BN":
            ax.axhline(1000, color="#555555", ls=":", lw=.85)
        wins = (pairs.Dual_anchor_II < pairs.Shared_anchor).sum()
        ax.set_title(f"{title} · {wins}/10 lower", loc="left", fontsize=9.5)
        ax.set(xlim=(-.2, 1.2), xticks=[0,1], xticklabels=["Shared", "Dual II"],
               yscale="log", ylabel="PBE MAE (meV/Å)")
    fig.savefig(tmp/"paired.pdf")
    plt.close(fig)
    stack([tmp/"reference.pdf",tmp/"reversal.pdf",tmp/"paired.pdf"],"Fig2_dual_reference")
    # Preserve the four original MD panels and all four original 3BPA evaluation panels.
    from plot_stage5_fig3 import main as scaling
    scaling(output=tmp/"scaling", letters="efgh")
    from plot_stage5_fig5 import main as molecular_md
    molecular_md(output=tmp/"molecular_md")
    stack([tmp/"molecular_md.pdf",tmp/"scaling.pdf"],"FigS6_dynamics_and_scaling")


def mechanism():
    multi=pd.read_csv(RA/"p0_multiseed_branch_interpolation.csv")
    four=pd.read_csv(RA/"option2b_4curves_interpolation.csv")
    raw=pd.read_csv(RA/"option2_weight_and_drift_raw.csv")
    fig,axes=plt.subplots(4,3,figsize=(10.2,10.2),layout="constrained")
    a,b,c,d,e,f=axes.flat[:6]
    for name,g in four.groupby("model"):
        label=name.replace("_Shared_s43","").replace("_"," ")
        a.plot(g.t,g.cBN_pbe_all,".-",label=label)
        d.plot(g.t,g.ZrC_drf_frz,":",alpha=.75)
    for seed,g in multi.groupby("seed"):
        for ax,key in [(b,"cBN_all_PBE_MAE"),(c,"directional_gain_J_eff"),(d,"SiC_frzSi_drift"),(e,"S_e_frzB_RMS_meV_A")]:
            ax.plot(g.t,g[key],".-",label=str(seed))
        end=g.iloc[-1];f.scatter(end.dW_elem_F,end.cBN_frzB_drift,marker="x",color="#252525")
        f.annotate(str(seed),(end.dW_elem_F,end.cBN_frzB_drift),xytext=(3,3),textcoords="offset points",fontsize=6)
    for ax,title,y in zip([a,b,c,d,e],["a   Four representations · s43","b   Small Tucker · three seeds","c   Effective directional gain","d   SiC and ZrC selectivity","e   Directional sensitivity"],
            ["c-BN PBE MAE (meV/Å)","c-BN PBE MAE (meV/Å)","Frozen-B gain (meV/Å per norm)","Frozen-species drift (meV/Å)","Frozen-B RMS derivative (meV/Å)"]):
        ax.set_title(title,loc="left");ax.set(xlabel="Element increment fraction, t",ylabel=y,yscale="log")
    a.legend();b.legend(title="Training seed")
    for name,group,method in [("Unanchored","MainSmall_p1a_multiseed","Tucker3D_SReg0"),("DirectMask","S9_small","DirectMask_SharedAnchor"),("Medium","S10_medium","Shared_anchor")]:
        g=raw[(raw.group==group)&(raw.method==method)]
        f.errorbar(g.dW_elem_F.mean(),g.cBN_drift_frozen.mean(),xerr=g.dW_elem_F.std(),yerr=g.cBN_drift_frozen.std(),fmt="s",label=name)
    g=pd.read_csv(RA/"option2b_2d_lora_norms_raw.csv").query("method=='Masked2D_LoRA_Shared'")
    f.errorbar(g.dW_elem_F.mean(),g.cBN_drf_frz.mean(),xerr=g.dW_elem_F.std(),yerr=g.cBN_drf_frz.std(),fmt="s",label="2D LoRA")
    groups=[raw[(raw.group==group)&(raw.method==method)] for group,method in [
        ("MainSmall_p1a_multiseed","Tucker3D_SReg5e4_EReg2e4"),("MainSmall_p6_elem_reg","Tucker3D_SReg5e4_EReg5e5"),("MainSmall_p6_elem_reg","Tucker3D_SReg5e4_EReg1e5"),("MainSmall_p1a_multiseed","Tucker3D_SReg5e4")]]
    f.errorbar([g.dW_elem_F.mean() for g in groups],[g.cBN_drift_frozen.mean() for g in groups],
               xerr=[g.dW_elem_F.std() for g in groups],yerr=[g.cBN_drift_frozen.std() for g in groups],fmt="o-",ms=3,label="Element penalty sweep")
    strict=raw.query("group=='MainSmall_p1b_acac' and method=='Tucker3D_StrictZero'").iloc[0]
    d.axhline(strict.SiC_drift_frozen,ls="--",color="#555",label="AcAc StrictZero · SiC")
    d.set_ylim(top=4200)
    d.legend(fontsize=5.4,loc="upper left",ncol=2)
    f.axvspan(15,20,color="#e5c789",alpha=.3)
    f.set(yscale="log",xlabel="Element displacement (Frobenius norm)",ylabel="c-BN frozen-B drift (meV/Å)")
    f.set_title("f   Displacement and drift",loc="left");f.legend(fontsize=5.5)
    paths = pd.read_csv(RA/"planB_multicrystal_directional_sensitivity_curves.csv")
    for ax, (crystal, frozen, panel) in zip(axes[2], [("BN","B","g"), ("SiC","Si","h"), ("ZrC","Zr","i")]):
        for seed, curve in paths[paths.crystal==crystal].groupby("seed"):
            ax.plot(curve.t, curve.J_eff, ".-", label=str(seed), ms=3)
        display = "c-BN" if crystal=="BN" else crystal
        ax.set_title(f"{panel}   {display} · frozen {frozen}", loc="left")
        ax.set(xlabel="Element increment fraction, t", ylabel="Directional gain (meV/Å per norm)",
               yscale="log", ylim=(.1,650))
        if panel=="g":
            ax.legend(title="Training seed", ncol=3, fontsize=6)
    sens10 = pd.read_csv(RA/"final_10seed_directional_sensitivity.csv")
    ax_j, ax_k, ax_l = axes[3]
    bn10 = sens10[sens10.crystal == "BN"]
    ax_j.scatter(bn10.dW_elem_F, bn10.pbe_all_MAE, s=26, color=COL[0], zorder=3)
    for r in bn10.itertuples(index=False):
        ax_j.annotate(str(int(r.seed)), (r.dW_elem_F, r.pbe_all_MAE), xytext=(3, 2), textcoords="offset points", fontsize=6)
    ax_j.axhline(1000, color="#555", ls=":", lw=.8)
    ax_j.text(.04, .62, "r = +0.140\nρ = +0.055", transform=ax_j.transAxes, va="top", fontsize=7.2,
              bbox=dict(boxstyle="round,pad=.25", fc="white", ec="#cccccc", alpha=.9))
    ax_j.set_title("j   c-BN · 10 seeds · scalar norm", loc="left")
    ax_j.set(xlabel=r"Element displacement $\|\Delta W_e\|_F$", ylabel="c-BN PBE MAE (meV/Å)", ylim=(0, 8400))

    ax_k.scatter(bn10.integrated_J_eff, bn10.pbe_all_MAE, s=26, color=COL[1], zorder=3)
    for r in bn10.itertuples(index=False):
        ax_k.annotate(str(int(r.seed)), (r.integrated_J_eff, r.pbe_all_MAE), xytext=(3, 2), textcoords="offset points", fontsize=6)
    ax_k.axhline(1000, color="#555", ls=":", lw=.8)
    ax_k.text(.04, .94, "r = +0.974\nρ = +0.976", transform=ax_k.transAxes, va="top", fontsize=7.2,
              bbox=dict(boxstyle="round,pad=.25", fc="white", ec="#cccccc", alpha=.9))
    ax_k.set_title("k   c-BN · 10 seeds · integrated gain", loc="left")
    ax_k.set(xlabel=r"Integrated gain $\int_0^1 J_{\mathrm{eff}}(t)\,dt$", ylabel="c-BN PBE MAE (meV/Å)", ylim=(0, 8400))

    for crystal, col, mk, lab in [("SiC", COL[2], "o", "SiC (r=+0.955, ρ=+0.976)"), ("ZrC", COL[3], "s", "ZrC (r=+0.142, ρ=+0.188)")]:
        sub = sens10[sens10.crystal == crystal]
        ax_l.scatter(sub.integrated_J_eff, sub.pbe_all_MAE, s=26, color=col, marker=mk, label=lab, zorder=3)
    ax_l.set_title("l   SiC & ZrC · 10 seeds · integrated gain", loc="left")
    ax_l.set(xscale="log", yscale="log", xlabel=r"Integrated gain $\int_0^1 J_{\mathrm{eff}}(t)\,dt$", ylabel="All-atom PBE MAE (meV/Å)")
    ax_l.legend(fontsize=6.3, loc="upper left")
    save(fig,"Fig3_directional_response")


def dynamics():
    fig,axes=plt.subplots(2,2,figsize=(8.2,6.2),layout="constrained")
    a,b,c,d=axes.flat
    md=RA/"table_s13_md"
    names=["ZeroShot_small","DirectMask_Shared_s43","Masked2D_LoRA_Shared_s43","Tucker3D_Dual_II_s43","Tucker3D_Shared_s43"]
    labels=["Pretrained","DirectMask","2D LoRA","Dual II","Shared Tucker"]
    for i,(name,label) in enumerate(zip(names,labels)):
        g=pd.read_csv(md/f"md_cBN_{name}_timeseries.csv")
        a.plot(g.time_ps,g.temp_K,color=COL[i],lw=.65,label=label,marker="o" if len(g)<5 else None,ms=3)
        g=pd.read_csv(md/f"md_SiC_{name}_rdf.csv");b.plot(g.r_A,g.g_r,lw=1,color=COL[i],label=label)
    a.set(xscale="symlog",xlabel="Time (ps)",ylabel="Instantaneous temperature (K)");a.set_xscale("symlog",linthresh=.01)
    a.set_xticks([0,.01,.1,1,10],["0",".01",".1","1","10"]);a.legend(ncol=2)
    b.set(xlabel="Pair distance (Å)",ylabel="Total g(r)")
    g=pd.read_csv(RA/"p0_cbn_md_timestep_and_multiseed.csv")
    for i,row in g.iterrows():
        ok=row.status=="Survived"
        c.scatter(i,row.max_T_K,c=COL[2 if ok else 1],marker="o" if ok else "X")
    labs=[x.split("_s")[-1]+"\n"+str(t) for x,t in zip(g.model,g.dt_fs)]
    c.set(xticks=range(8),xticklabels=labs,xlabel="Training seed / timestep (fs)     |     last three: Dual II",ylabel="Maximum sampled T (K)")
    c.axhline(1500,ls=":",color="#555");c.text(.98,.92,"× failed by 0.010 ps\n● completed 10 ps",ha="right",va="top",transform=c.transAxes,fontsize=7)
    ev=pd.read_csv(OOS/"eos_raw_EV_curves.csv").query("formula=='BN'")
    for name,label in [("ZeroShot","Pretrained"),("Shared_anchor","Shared"),("Dual_anchor_II","Dual II")]:
        sub=ev[ev.method==name];sub=sub if name=="ZeroShot" else sub[sub.seed==43]
        d.plot(sub.volume_A3,sub.rel_energy_eV,".-",label=label)
    d.set(xlabel="Supercell volume (Å³)",ylabel="E − minimum sampled E (eV)");d.legend()
    for ax,title in zip(axes.flat,["a   c-BN temperature · original trajectories","b   SiC pair structure · original trajectories","c   c-BN step and seed audit · independent stream","d   c-BN hydrostatic scan · seed 43"]):ax.set_title(title,loc="left")
    save(fig,"Fig4_crystal_dynamics")


def calibration():
    fig=plt.figure(figsize=(9.8,7.6),layout="constrained")
    grid=fig.add_gridspec(3,6)
    sets=[("3BPA","results/p1a_unified_full_raw.csv","3bpa","f300_mae_meV_A"),("AcAc","results/p1b_acac_raw.csv",None,"f300_mae_meV_A"),("LiPS","results/p2a_lips_raw.csv","lips","lips_f_meV_A")]
    for col,(system,file,extra,target) in enumerate(sets):
        data=pd.read_csv(file);data=data[data.train_frames.isin([10,25,50])]
        if extra:data=pd.concat([data,pd.read_csv(NEST/f"{extra}_nested100_v2_raw.csv")])
        for j,metric in enumerate([target,"inorg_f_meV_A"]):
            ax=fig.add_subplot(grid[j,col*2:col*2+2])
            for key,label,color,mk,ls in METHODS:
                g=data[data.method==key].groupby("train_frames")[metric]
                u=g.mean();ax.errorbar(u.index,u,yerr=g.std(),color=color,marker=mk,ls=ls,ms=3,capsize=2,label=label)
            ax.set(xlabel="Training frames",ylabel="Force MAE (meV/Å)" if j==0 else "Base-relative drift (meV/Å)")
            ax.set_title(f"{'abc'[col]}   {system} · "+("target" if j==0 else "disjoint retention"),loc="left")
            if col==0 and j==0:ax.legend()
    ax=fig.add_subplot(grid[2,:3]);med=pd.read_csv(RA/"table_s10_raw.csv")
    mild=pd.read_csv(RA/"table_s10b_medium_mild_raw.csv")
    keys=["BN_pbe_all","BN_pbe_frozen","SiC_pbe_all","ZrC_pbe_all"]
    for i,(label,g) in enumerate([("Shared",med[med.method=="Shared_anchor"]),("Mild",mild),("Strong",med[med.method=="Dual_anchor_II"])]):
        ax.errorbar(np.arange(4)+.12*(i-1),g[keys].mean(),yerr=g[keys].std(),fmt="o",ms=4,capsize=2,label=label)
    base=pd.read_csv(RA/"option2_zeroshot_pbe_baselines.csv").iloc[1]
    ax.scatter(range(4),base[["cBN_pbe_all","cBN_pbe_frozen","SiC_pbe_all","ZrC_pbe_all"]],marker="_",label="Base",color="black")
    ax.set(xticks=range(4),xticklabels=["c-BN all","c-BN B","SiC","ZrC"],ylabel="PBE MAE (meV/Å)");ax.legend(ncol=2)
    ax.set_title("d   Medium backbone · fixed penalties",loc="left")
    ax=fig.add_subplot(grid[2,3:]);g=pd.read_csv(RA/"table_s11b_efficiency.csv")
    for i,(r,lab) in enumerate(zip(g.itertuples(),["Tucker","Dual II","2D LoRA","DirectMask","Full FT","Proxy EWC"])):
        ax.scatter(r.peak_vram_GB,r.total_200ep_min,s=22);ax.annotate(lab,(r.peak_vram_GB,r.total_200ep_min),xytext=(3,3),textcoords="offset points",fontsize=7)
    ax.margins(x=.24,y=.2);ax.set(xlabel="Peak training VRAM (GiB)",ylabel="Projected 200 epochs (min)")
    ax.set_title("e   RTX 5060 · ten timed epochs",loc="left")
    save(fig,"Fig5_scaling_calibration")


if __name__=="__main__":
    with TemporaryDirectory() as folder:extended_panels(Path(folder))
    mechanism();dynamics();calibration()

