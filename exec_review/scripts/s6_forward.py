"""第 6 节：13 条安全规则“测过没有”和“启用没有”分开；正式前向天数；券商接口当时怎么说（只读）。几秒。
python3 s6_forward.py        只汇总已有文件
python3 s6_forward.py ask    再问一次券商接口，追加一行存证（只读）"""
import json
import re
import sys
from datetime import datetime, timezone

from base import *  # noqa
from base import HERE, OUT, ROOT, save

P3 = ROOT / "strategy_research_phase3"
LOG = OUT / "s3_可借证据.jsonl"


def ask():
    """今天能不能借、收多少保证金。账户只留权限和倍数，不存账号。"""
    sys.path.insert(0, str(ROOT))
    import daybot as bot
    a = {s: bot.call("GET", f"{bot.BROKER}/assets/{s}") for s in ("TQQQ", "QQQ", "QQQM", "SGOV")}
    c = bot.call("GET", f"{bot.BROKER}/account")
    row = {"查询时间UTC": datetime.now(timezone.utc).isoformat(timespec="seconds"), "来源": "Alpaca 模拟盘接口 /v2/assets、/v2/account，只读", "基金": {s: {k: x.get(k) for k in ("tradable", "marginable", "shortable", "easy_to_borrow", "borrow_status", "margin_requirement_long", "margin_requirement_short")} for s, x in a.items()}, "账户权限": {k: c.get(k) for k in ("multiplier", "shorting_enabled", "account_blocked", "trading_blocked")}}
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return row


def rules():
    c = json.loads((P3 / "Risk_Management/recommended_risk_config.json").read_text())
    t = pd.read_csv(P3 / "Raw_Results/risk_tests.csv")
    z = pd.read_csv(P3 / "Raw_Results/risk_limits.csv")
    col = z.columns[0]
    rows = []
    for n in dict.fromkeys(z[col]):
        x = t[t.场景.astype(str).str.contains(re.escape(str(n))) | t.实际.astype(str).str.contains(re.escape(str(n)))]
        rows.append({"规则": n, "离线测试条数": len(x), "离线测试": "全过" if len(x) and (x.通过 == "是").all() else "没有单独测试" if not len(x) else "有没过的", "真实模拟盘上测过": "没有", "现在启用": "启用" if c["confirmed"] else "没启用（confirmed=false，要你本人确认）", "标签": "离线测试，不是实测"})
    return save(pd.DataFrame(rows), "s6_13条规则")


def paper():
    """2026-12-23 模拟盘的 8 单，对当时买卖中间价。模拟成交不是真成交。"""
    o = pd.read_csv(ROOT / "strategy_research_phase2/Forward_Testing/records/orders_A.csv")
    c = ["日期", "信号产生时间", "代码", "买卖", "委托股数", "报价_买一", "报价_卖一", "模拟_提交时间", "模拟_成交时间", "模拟_等待秒", "模拟_成交价", "模拟_状态", "偏差_模拟成交对真实报价中间bp"]
    return save(o[c].assign(标签="模拟盘回报，不能证明真实滑点"), "s6_模拟盘成交")


def days_():
    f = sorted((ROOT / "forward_live/records").glob("20*.jsonl"))
    r = {"正式记录从哪天起": "2026-12-28", "正式前向天数": len(f), "20 天执行验收": "还不能判", "60 天执行验收": "还不能判", "126、252、504 天复查": "还不能判", "机器人自己跑过的日子": "2026-12-23 一天（旧版规则、QQQ 成交，当天重启过，只作参考，不算正式）", "回放能不能顶替": "不能，第二版会拒收事后补写的行"}
    return save(pd.DataFrame(r.items(), columns=["项目", "现在"]), "s6_前向状态")


if __name__ == "__main__":
    if sys.argv[1:] == ["ask"]:
        print(json.dumps(ask(), ensure_ascii=False)[:600])
    for t in (rules(), paper(), days_()):
        print(t.to_string())
