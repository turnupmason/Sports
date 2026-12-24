"""钱都放在哪里：每分钟日内仓、波段、短债、现金各占净值几成。只描述。"""
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'exec_review/scripts'))
from base import *
for v in ("B+","A2"):
    T,_,mv=play(v,keep=True); live=np.ones((len(T),390),bool); live[half[days.get_indexer(T.index)],210:]=False
    n=mv.sum(2); x=[mv[...,i]/n for i in range(4)]
    print("==",v)
    for nm,sel in {"盘中":live, }.items():
        a=np.abs(x[0])[sel]; s=x[1][sel]; b=x[2][sel]; c=x[3][sel]
        used=a+s+b
        print(nm,"日内仓平均",a.mean().round(3),"波段",s.mean().round(3),"短债",b.mean().round(3),"现金",c.mean().round(3))
        print("  合计用钱平均",used.mean().round(3),"用钱<90%的时间",(used<.9).mean().round(3),"<95%",(used<.95).mean().round(3),">100%(借钱)",(used>1).mean().round(3),"最高",used.max().round(2))
        print("  空闲现金：平均",np.maximum(1-used,0).mean().round(3))
        print("  有日内仓的时间",(a>0).mean().round(3),"有波段的时间",(s>0).mean().round(3))
        g=a*3+s; print("  等效倍 平均",g.mean().round(2),"0倍时间",(g<.01).mean().round(3),"分位50/90/99",np.quantile(g,[.5,.9,.99]).round(2))
        print("  日内仓在时金额占比 中位/最大",np.median(a[a>0]).round(3),a.max().round(3))
    cl=mv[:,389]/n[:,389:390]
    w=pd.Series(cl[:,1],T.index)
    print("过夜 波段占比分布",pd.cut(w,[-1,.01,.45,.85,1.25,2]).value_counts(normalize=True).sort_index().round(3).to_dict())
    print("过夜 短债平均",cl[:,2].mean().round(3),"现金平均",cl[:,3].mean().round(3), "借钱过夜的天",(cl[:,3]<-.01).mean().round(3))
    for w0 in (0,.375,.75,1.125,1.5):
        m=np.abs(cl[:,1]-w0)<.1
        if m.any(): print("  波段",w0,"天占",m.mean().round(3),"短债",cl[m,2].mean().round(3),"现金",cl[m,3].mean().round(3))
    if v=="B+": print((mv[-6:,[30,200,379,389]]/n[-6:][:,[30,200,379,389],None]).round(2).tolist(), T.nav.tail(3).round(0).tolist())
