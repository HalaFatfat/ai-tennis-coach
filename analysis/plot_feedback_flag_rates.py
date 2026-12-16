# Figure for report Section 4.3.2: per-player flag rates, experts vs beginners,
# in CV (single spread), THETIS test (deployed) and external clips. Withheld strokes excluded.
# Run from the repo root:  python -m analysis.plot_feedback_flag_rates
import pandas as pd, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
U='results/'
cv=pd.read_csv(U+'cv/cv_players.csv')[['participant_id','skill_level','flag_rate_single']].rename(columns={'flag_rate_single':'flag'})
def per(f):
    d=pd.read_csv(U+f); d=d[d.status!='insufficient_evidence']
    return d.groupby(['participant_id','skill_level']).status.apply(lambda s:(s=='ok').mean()).rename('flag').reset_index()
sets=[('Cross-validation\n(47 players)',cv),('THETIS test\n(8 players)',per('c6_feedback_test_final.csv')),('External clips\n(39 players)',per('c6_own_feedback.csv'))]
plt.rcParams.update({'font.size':8,'font.family':'serif'})
fig,ax=plt.subplots(figsize=(3.4,2.3))
col={'expert':'#1f6fb4','beginner':'#d9731a'}; rng=np.random.default_rng(1)
for i,(name,d) in enumerate(sets):
    for j,(lvl,off) in enumerate([('expert',-0.18),('beginner',0.18)]):
        v=d[d.skill_level==lvl].flag.values
        x=i+off+rng.uniform(-0.07,0.07,len(v))
        ax.scatter(x,v*100,s=10,color=col[lvl],alpha=0.6,lw=0,label=lvl.capitalize()+'s' if i==0 else None)
        ax.hlines(v.mean()*100,i+off-0.13,i+off+0.13,color=col[lvl],lw=2)
ax.set_xticks(range(3)); ax.set_xticklabels([s[0] for s in sets])
ax.set_ylabel('Flag rate per player (%)'); ax.set_ylim(-4,104)
ax.spines[['top','right']].set_visible(False); ax.grid(axis='y',lw=0.3,alpha=0.5)
ax.legend(frameon=False,loc='upper center',ncol=2,bbox_to_anchor=(0.5,1.13))
fig.tight_layout(); fig.savefig(U+'c6_feedback_flag_rates.pdf'); fig.savefig(U+'c6_feedback_flag_rates.png', dpi=200)
for n,d in sets: print(n.split('\n')[0], d.groupby('skill_level').flag.agg(['mean','median','count']).round(3).to_dict())
