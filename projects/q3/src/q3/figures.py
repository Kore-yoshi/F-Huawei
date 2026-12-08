"""读取已有表格生成原版九组图；不拟合、不优化、不加载 Q1 全系数。"""
import json
from types import SimpleNamespace
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from .common import OUT

def _read(name):
    p=OUT/"tables"/name
    return pd.read_csv(p) if p.is_file() else None


def _savefig(fig,name,source):
    fig.tight_layout()
    for ext in ["png","pdf"]:
        fig.savefig(OUT/"figures"/f"{name}.{ext}",dpi=170,bbox_inches="tight")
    plt.close(fig)
    return dict(figure=name,source_csv="|".join(source),status="computed")


def figures(alloc,bridge):
    plt.rcParams.update({"font.size":9,"axes.unicode_minus":False})
    records=[]
    a=alloc.query("grid == 'main' and cost == 'exp' and Lctx == 2048").sort_values("log10C")
    if len(a):
        fig,ax=plt.subplots(3,1,figsize=(8,9),sharex=True)
        for axis,col,scale,label in zip(ax,["N_B","D_B","Q"],[1,1,1],["N (billion parameters)","D (billion tokens)","Q"]):
            axis.plot(a.log10C,a[col]);axis.set_ylabel(label);axis.grid(alpha=.3)
        ax[2].set_xlabel("log10 compute budget (FLOPs)")
        records.append(_savefig(fig,"optimal_N_D_Q",["optimal_allocations.csv"]))
        fig,ax=plt.subplots(figsize=(8,4))
        ax.stackplot(a.log10C,a.strain,a.sattn,a.squality,labels=["training","attention","quality"])
        ax.set(xlabel="log10 budget",ylabel="compute fraction",ylim=(0,1));ax.legend(loc="upper right")
        records.append(_savefig(fig,"cost_shares",["optimal_allocations.csv"]))
    main=alloc.query("grid == 'main'")
    if len(main):
        z=main[main.Lctx==2048].copy()
        states=np.where(z.Q-z.Q0<1e-6,0,np.where(1-z.Q<1e-6,2,1))
        state=z.assign(state=states)
        piv=state.pivot(index="cost",columns="log10C",values="state").reindex(index=["exp","power","log"])
        fig,ax=plt.subplots(figsize=(9,3));im=ax.imshow(piv.to_numpy(),vmin=0,vmax=2,cmap="viridis",aspect="auto")
        ticks=np.linspace(0,len(piv.columns)-1,11).astype(int)
        ax.set_xticks(ticks,[f"{x:.1f}" for x in piv.columns[ticks]]);ax.set_yticks(range(len(piv.index)),piv.index)
        ax.set(xlabel="log10 budget",ylabel="cost function",title="Quality state at Lctx=2048: 0 lower, 1 interior, 2 upper")
        fig.colorbar(im,ax=ax)
        records.append(_savefig(fig,"quality_regimes",["optimal_allocations.csv"]))
    rec=_read("optimal_recipes_long.csv");near=_read("near_optimal_sets.csv")
    if rec is not None and len(a):
        p=rec[rec.run_id.isin(a.run_id)].pivot(index="domain",columns="run_id",values="share").reindex(bridge.names)
        p=p.reindex(columns=a.run_id)
        fig,ax=plt.subplots(figsize=(12,6));im=ax.imshow(p.to_numpy(),aspect="auto",vmin=0,cmap="magma")
        ax.set_yticks(range(17),bridge.names,fontsize=7)
        ids=np.linspace(0,len(a)-1,11).astype(int);ax.set_xticks(ids,[f"{x:.1f}" for x in a.log10C.iloc[ids]])
        marked=set(near.run_id)&set(a.run_id) if near is not None and len(near) else set()
        if marked:
            for j,rid in enumerate(a.run_id):
                if rid in marked:ax.axvline(j,color="white",linewidth=.7,alpha=.8)
        ax.set(xlabel="log10 budget",title=f"Optimal named recipe shares; marked budgets with near-optimal structural alternatives: {len(marked)}")
        fig.colorbar(im,ax=ax,label="share")
        records.append(_savefig(fig,"recipe_heatmap",["optimal_allocations.csv","optimal_recipes_long.csv","near_optimal_sets.csv"]))
    if len(main):
        fig,ax=plt.subplots(figsize=(8,4))
        for L,g in main[main.cost=="exp"].groupby("Lctx"):
            ax.plot(g.log10C,g.Loss,label=f"L={L}")
        ax.set(xlabel="log10 budget",ylabel="conditional Loss");ax.legend();ax.grid(alpha=.3)
        records.append(_savefig(fig,"context_loss_budget",["optimal_allocations.csv"]))
    ctx=_read("C7_context_scenarios.csv")
    if ctx is not None:
        fig,ax=plt.subplots(figsize=(8,4));ax.plot(ctx.Lctx,ctx.attn_over_train,"o-")
        ax.axvline(30000,color="red",linestyle="--",label="theoretical Lcrit=30000")
        ax.set(xscale="log",xlabel="context tokens",ylabel="attention / training FLOPs")
        ax.legend();ax.grid(alpha=.3)
        records.append(_savefig(fig,"attention_critical",["C7_context_scenarios.csv","attention_critical.csv"]))
    ev=_read("event_refinement_log.csv")
    if ev is not None:
        fig,ax=plt.subplots(figsize=(8,4))
        if len(ev):
            groups=list(ev.groupby("event_id"))[:12]
            for eid,g in groups:
                g=g.sort_values("log10C")
                xx=g.log10C.to_numpy(float)
                ax.plot(xx,g.best_Loss.to_numpy(float),"o-",label=eid)
                ax.fill_between(xx,g.min_branch_Loss.to_numpy(float),g.max_branch_Loss.to_numpy(float),alpha=.13)
            ax.legend(fontsize=6,ncol=3)
        else:ax.text(.5,.5,"No refined branch candidate observed",ha="center",va="center",transform=ax.transAxes)
        ax.set(xlabel="log10 budget",ylabel="best tracked branch Loss")
        records.append(_savefig(fig,"event_branches",["event_refinement_log.csv","structural_events.csv"]))
    unc=_read("conditional_uncertainty_summary.csv");env=_read("structural_scenario_envelopes.csv")
    if unc is not None and env is not None:
        z=unc[(unc.kind=="paired_parameter")&(unc.metric=="Loss")]
        e=env[env.axis=="mapping"]
        fig,ax=plt.subplots(figsize=(8,4))
        if len(z):ax.errorbar(np.log10(z.budget_FLOPs),z["median"],yerr=[z["median"]-z.q025,z.q975-z["median"]],fmt="o-",label="paired parameter 2.5–97.5%")
        if len(e):ax.fill_between(np.log10(e.budget.to_numpy(float)),e["min"].to_numpy(float),e["max"].to_numpy(float),alpha=.25,label="mapping scenario envelope")
        ax.set(xlabel="log10 budget",ylabel="conditional Loss");ax.legend();ax.grid(alpha=.3)
        records.append(_savefig(fig,"uncertainty_vs_scenario",["conditional_uncertainty_summary.csv","structural_scenario_envelopes.csv"]))
    bounded=_read("bounded_support_control.csv")
    if bounded is not None:
        fig,ax=plt.subplots(1,2,figsize=(10,4))
        ax[0].plot(a.log10C,a.N_above_B1_max_factor,label="N / B1 max")
        ax[0].plot(a.log10C,a.D_above_B1_max_factor,label="D / B1 max")
        ax[0].axhline(1,color="grey",lw=.7);ax[0].set(xlabel="log10 budget",ylabel="outside-support factor");ax[0].legend()
        z=a[a.budget_FLOPs.isin(bounded.budget)]
        ax[1].plot(np.log10(z.budget_FLOPs),z.Loss,"o-",label="unbounded")
        ax[1].plot(np.log10(bounded.budget),bounded.Loss,"s-",label="B1 rectangle")
        ax[1].set(xlabel="log10 budget",ylabel="conditional Loss");ax[1].legend()
        records.append(_savefig(fig,"support_and_bounded",["optimal_allocations.csv","bounded_support_control.csv"]))
    pd.DataFrame(records).to_csv(OUT/"figures"/"figure_source_map.csv",index=False)
    return records


def run():
    summary=json.loads((OUT/"models/frozen_bridge_summary.json").read_text(encoding="utf8"))
    alloc=pd.read_csv(OUT/"tables/optimal_allocations.csv")
    return figures(alloc,SimpleNamespace(names=summary["input_domains"]))
