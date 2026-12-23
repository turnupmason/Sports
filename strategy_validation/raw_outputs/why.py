import sys; sys.path.insert(0,"/home/user/sports/strategy_validation/scripts")
import numpy as np,pandas as pd, engine as E, t00_baseline as T0
from common import *
b=E.Book(); V,legs=E.versions(b); o=T0.original()["B"]
import combo; from options import series
from honest import votes
z=combo.legs(1); g=pd.read_pickle(E.US/"luck.pkl")["QQQ"]; six=g[list(E.SIX)].mean(axis=1)
leg,w,_=V["B"]; mk=b.mk
sz=pd.Series(np.nan_to_num(np.minimum(.02/mk.vol(14),2)),mk.days)
unit=pd.Series(leg[0]-leg[1]*1e-4,mk.days)*sz
ow=votes()[0]
sd=series("NASDAQ100").pct_change().rolling(14).std().shift().reindex(z.index); osz=(.02/sd).clip(upper=2)
r,T=b.run(leg,w,table=True)
d=pd.DataFrame({"原总":o,"新总":r,"原日内(满)":six,"新日内(满)":unit,"原仓":ow.shift().reindex(o.index)*1.5,"新仓前收":T["波段倍数"].shift(),"原size":osz,"新size":sz,"缺口":pd.Series(mk.o0/b.prev-1,mk.days),"当天":pd.Series(mk.close/b.prev-1,mk.days)}).reindex(o.index)
d["差"]=d.新总-d.原总
print(d["2020-02-19":"2020-03-25"].round(4).to_string())
print("差最大的日子\n",d.loc[d.差.abs().nlargest(15).index].round(4).to_string())
print("日内满仓 每年差",(d["新日内(满)"]-d["原日内(满)"]).mean()*252, "相关",d["新日内(满)"].corr(d["原日内(满)"]),"size差>.05天数",((d.原size-d.新size).abs()>.05).sum(),"投票不同天数",(pd.Series(w,mk.days).reindex(o.index)!=ow.reindex(o.index)).sum())
