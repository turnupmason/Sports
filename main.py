"""NBA 预测。用法：
  python main.py update     下载或更新比赛数据
  python main.py prices [2027]   抓某赛季的真实价格（DraftKings、Polymarket）
  python main.py profit [2027]   用真实价格算回报率
  python main.py mine       因子挖掘报告
  python main.py backtest [--last-lineup]
                            逐赛季向前回测，和收盘盘口比；--last-lineup 假装不知道当天首发
  python main.py predict [2026-12-25] [--out "球员,球员"] [--in "球员"]
                            预测比分并记进 data/picks.csv。当天早上 10 点前走早盘策略，之后走临场策略。首发和伤停自动获取，也可用 --out/--in 改
  python main.py grade      用真实赛果给 data/picks.csv 打分（先运行 update 和 prices）
"""
import argparse
from datetime import datetime, timedelta, timezone
from statistics import NormalDist
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import ev
import factors
import lineups as feeds
import nba
import prices

ET = ZoneInfo("America/New_York")
PICKS = ev.DATA / "picks.csv"
PICK_COLUMNS = ["made_at", "game_id", "start", "rule", "kind", "line", "edge", "chosen", "odds"]
KINDS = {"margin": ("分差", "差:", 0.95), "total": ("总分", "和:", 0.85)}
TOP = 0.25  # 只看预计偏差最大的四分之一
# 挖过但不进模型：没有一个在两段数据里都显著，加进去后 2021–2026 分差误差从 10.70 变成 10.74
UNUSED = """平均身高 平均体重 平均年龄 出手质量 放对手出手质量 近10场投篮运气 近10场对手投篮运气 篮下出手占比 放对手篮下占比
近10场第四节分差 市场评分 市场总分评分 赛季末弱队 赛季末强队 本季第几次交手 全国直播 市场评分差 出手质量相克""".split()
OPEN_GAP = 3  # 模型和 DraftKings 早盘差这么多分才下。2026 和 2027 赛季共 1109 注，回报 +9.6% ± 5.6%
HALF_SPREAD = 0.005  # Polymarket 主盘口买卖价差约 1 分钱


def ridge():
    return make_pipeline(StandardScaler(), RidgeCV(np.logspace(1, 5, 17)))


def factor_columns(f, prefix):
    return f[[c for c in f if c.startswith((prefix, "场:")) and c.split(":")[1] not in UNUSED]].to_numpy(float)


def actual(f, kind):
    return (f.home_score - f.away_score if kind == "margin" else f.home_score + f.away_score).to_numpy(float)


def market(f, kind):
    return (-f.home_point if kind == "margin" else f.over_under).to_numpy(float)


def inputs(f, kind):
    h, a = f[["h_" + n for n in nba.NAMES]].to_numpy(float), f[["a_" + n for n in nba.NAMES]].to_numpy(float)
    if kind == "margin":
        return np.hstack([h - a, f[["home_court", "home_edge", "hca", "playoff"]].to_numpy(float), factor_columns(f, "差:")])
    # 因子对总分模型没有帮助（2017–2020 误差 14.58 对 14.59），只放进下面的盘口偏差模型
    return np.hstack([h + a, f[["mu", "mu_pace", "playoff"]].to_numpy(float)])


def score_model(train, test, kind):
    """基本面预测，不看盘口。越近的赛季权重越高。返回 (预测, 误差标准差)。"""
    w = KINDS[kind][2] ** (train.season.max() - train.season.to_numpy())
    x, y = inputs(train, kind), actual(train, kind)
    model = ridge().fit(x, y, ridgecv__sample_weight=w)
    return model.predict(inputs(test, kind)), np.sqrt(np.average((y - model.predict(x)) ** 2, weights=w))


def edge_inputs(f, kind):
    line = f[["home_point", "over_under"]].to_numpy(float)
    return np.column_stack([factor_columns(f, KINDS[kind][1]), f[kind] - market(f, kind), line, np.abs(line[:, 0])])


def edge_model(train, test, kind):
    """预测盘口会错多少分。返回 (预测偏差, 值得下注的门槛, 误差标准差)。"""
    x, y = edge_inputs(train, kind), actual(train, kind) - market(train, kind)
    model = ridge().fit(x, y)
    return model.predict(edge_inputs(test, kind)), np.quantile(np.abs(model.predict(x)), 1 - TOP), y.std()


def walk_forward(f):
    """2021 赛季起每个赛季只用更早的赛季训练，得到真正样本外的 margin 和 total。"""
    f = f[f.season >= 2012]
    parts = []
    for season in range(2021, f.season.max() + 1):
        train, test = f[f.season < season], f[f.season == season]
        parts.append(test.assign(**{k: score_model(train, test, k)[0] for k in KINDS}))
    return pd.concat(parts)


def rate(edge, beat):
    q = beat != 0
    win = (np.sign(edge) == np.sign(beat))[q]
    return f"{win.mean():.1%} ± {1.96 * (.25 / len(win)) ** .5:.1%}（{len(win)} 注）"


def backtest(f):
    p = walk_forward(f).dropna(subset=["home_point", "over_under"])
    for kind, (name, *_) in KINDS.items():
        beat = actual(p, kind) - market(p, kind)
        print(f"\n{name}，{p.season.min()}–{p.season.max()} 赛季 {len(p)} 场。平均误差："
              f"模型 {np.abs(actual(p, kind) - p[kind]).mean():.2f}，收盘盘口 {np.abs(beat).mean():.2f}")
        edges, beats, picks = [], [], []
        for season in range(2023, p.season.max() + 1):
            train, test = p[p.season < season], p[p.season == season]
            edge, limit, _ = edge_model(train, test, kind)
            b, q = beat[p.season == season], np.abs(edge) >= limit
            print(f"  {season} 赛季 盘口偏差模型 选中的 {rate(edge[q], b[q])}")
            edges.append(edge), beats.append(b), picks.append(q)
        edge, b, q = map(np.concatenate, (edges, beats, picks))
        print(f"  合计 全部 {rate(edge, b)}；选中的 {rate(edge[q], b[q])}。-110 保本 52.4%")


def bets(edge, sd, fair, cost_a, cost_b, won):
    """a 是主队或大分。fair 是 a 去水后的概率，cost 是赢 1 块要花的钱，won 是 a 的结果（1、0，走盘 0.5）。
    只下算出来 EV>0 的，返回每注回报率。"""
    p = norm.cdf(norm.ppf(fair) + edge / sd)
    ev_a, ev_b = p / cost_a - 1, (1 - p) / cost_b - 1
    a = ev_a >= ev_b
    back = np.where(won == 0.5, 0, np.where(a, won, 1 - won) / np.where(a, cost_a, cost_b) - 1)
    return back[(np.maximum(ev_a, ev_b) > 0) & np.isfinite(won)]


def quotes(p, kind, source):
    """某个来源的 (fair, cost_a, cost_b, a 赢几分)。没有新鲜价格的是 NaN。"""
    if source.startswith("DK"):
        when, sides = "open" if "开盘" in source else "close", ("home", "away") if kind == "margin" else ("over", "under")
        a, b = (1 / p[f"dk_{when}_{x}"].to_numpy() for x in sides)
        return a / (a + b), a, b, actual(p, kind) - market(p, kind)
    col = "pm_ml" if "胜负盘" in source else "pm_spread" if kind == "margin" else "pm_total"
    fair = p[col].where(p[col + "_age"] < 3600).to_numpy()
    line = 0 if col == "pm_ml" else p[col + "_line"].to_numpy() * (-1 if kind == "margin" else 1)
    maker = "挂单" in source

    def cost(q):
        q = q if maker else q + HALF_SPREAD
        return q if maker else q + ev.FEES["polymarket"] * q * (1 - q)
    return fair, cost(fair), cost(1 - fair), actual(p, kind) - line


SOURCES = {"margin": ("DK 开盘", "DK 收盘", "Polymarket 吃单", "Polymarket 挂单", "Polymarket 胜负盘吃单"),
           "total": ("DK 开盘", "DK 收盘", "Polymarket 吃单", "Polymarket 挂单")}


def profit(full, stale, season):
    """用真实价格算钱。收盘和 Polymarket 用知道首发的 full；开盘时首发和裁判都没公布，用 stale。"""
    stale = stale.assign(**{c: 0.0 for c in stale if "裁判" in c})
    book, tables = pd.read_csv(prices.FILE), [walk_forward(t) for t in (full, stale)]
    print(f"\n{season} 赛季，每注下同样的钱（± 是 95% 误差）")
    for kind, sources in SOURCES.items():
        for source in sources:
            early = source == "DK 开盘"
            t = tables[early]
            past = t[t.season < season].dropna(subset=["home_point", "over_under"])
            p = t[t.season == season].merge(book, on="game_id")
            when = "open" if early else "close"
            p["home_point"], p["over_under"] = p[f"dk_{when}_spread"], p[f"dk_{when}_total"]
            p = p.dropna(subset=["home_point", "over_under"])
            edge, _, sd = edge_model(past, p, kind)
            fair, a, b, beat = quotes(p, kind, source)
            r = bets(edge, sd, fair, a, b, np.where(np.isfinite(fair), (np.sign(beat) + 1) / 2, np.nan))
            if len(r) > 1:
                print(f"  {KINDS[kind][0]} {source}：{len(r)} 注，回报 {r.mean():+.1%} ± {1.96 * r.std() / len(r) ** .5:.1%}")


def open_strategy(stale):
    """早盘策略：模型和 DraftKings 开盘差 OPEN_GAP 分以上就按开盘赔率下。各赛季回报和领先收盘的分数。"""
    p = walk_forward(stale.assign(**{c: 0.0 for c in stale if "裁判" in c})).merge(pd.read_csv(prices.FILE), on="game_id")
    print(f"\n早盘策略（和 DK 开盘差 {OPEN_GAP}+ 分）")
    for season, t in p.groupby("season"):
        for kind, (col, sign, a, b) in {"margin": ("spread", -1, "home", "away"), "total": ("total", 1, "over", "under")}.items():
            q = t.dropna(subset=[f"dk_open_{col}", f"dk_close_{col}", f"dk_open_{a}", f"dk_open_{b}"])
            line = sign * q[f"dk_open_{col}"].to_numpy()
            gap, beat = q[kind].to_numpy() - line, actual(q, kind) - line
            side, chosen = np.sign(gap), np.abs(gap) >= OPEN_GAP
            odds = np.where(side > 0, q[f"dk_open_{a}"], q[f"dk_open_{b}"])
            back = np.where(beat == 0, 0, np.where(np.sign(beat) == side, odds - 1, -1))[chosen]
            clv = (side * (sign * q[f"dk_close_{col}"].to_numpy() - line))[chosen]
            print(f"  {season} {KINDS[kind][0]}：{len(back)} 注，回报 {back.mean():+.1%} ± {1.96 * back.std() / len(back) ** .5:.1%}，"
                  f"平均比收盘好 {clv.mean():+.2f} ± {1.96 * clv.std() / len(clv) ** .5:.2f} 分")


def board(date, book):
    """最近一次快照里某家的盘口：{(客队, 主队): {home_point, over_under, home, away, over, under}}，和快照时间。"""
    if not list((ev.DATA / "basketball_nba").glob("*.json.gz")):
        return {}, None
    *_, last = ev.load("basketball_nba")
    out = {}
    for g in last["games"]:
        if ev.when(g["commence_time"]).astimezone(ET).date() != date.date():
            continue
        row = {}
        for m in (m for b in g["bookmakers"] if b["key"] == book for m in b["markets"]):
            side = {o["name"]: o for o in m["outcomes"]}
            if m["key"] == "spreads" and g["home_team"] in side and g["away_team"] in side:
                row |= {"home_point": side[g["home_team"]]["point"], "home": side[g["home_team"]]["price"], "away": side[g["away_team"]]["price"]}
            elif m["key"] == "totals" and {"Over", "Under"} <= side.keys():
                row |= {"over_under": side["Over"]["point"], "over": side["Over"]["price"], "under": side["Under"]["price"]}
        if len(row) == 6:
            out[g["away_team"], g["home_team"]] = row
    return out, ev.when(last["taken_at"])


def behind(games, date):
    """前三天有比赛却还没有赛果的球队，它们的数据是旧的。"""
    late = games[(games.game_date < date) & (games.game_date >= date - pd.Timedelta(days=3)) & ~games.status_type_completed.eq(True)]
    return set(late.home_id) | set(late.away_id)


def team_lineup(state, team, out, back, five=()):
    """上一场的名单，去掉 out、加上 back。five 是官方首发；没有时沿用上一场，不足五人按上场时间补。"""
    lineup = {p: s for p, s in state.last_names[team] if p not in out}
    five = [p for p in five if p not in out]
    if five:
        lineup = {p: False for p in lineup} | {p: True for p in five}
    lineup |= {p: state.p_start[p] > 0.5 for p in back if p in state.last_lineup[team] and p not in lineup}
    for p in sorted(lineup, key=lambda p: -state.p_exp[p]):
        if sum(lineup.values()) < 5:
            lineup[p] = True
    return list(lineup.items())


def predict(date, out, back):
    now = datetime.now(ET)
    # 早盘时首发和裁判没公布，训练数据也假装不知道，和回测一致
    early = now < datetime(date.year, date.month, date.day, 10, tzinfo=ET)
    f, state, extra, (games, box, _) = factors.table(until=date, lineups=not early)
    if early:
        f = f.assign(**{c: 0.0 for c in f if "裁判" in c})
    names = (box.dropna(subset="athlete_display_name").drop_duplicates("athlete_id", keep="last")
             .set_index("athlete_id").athlete_display_name)
    ids = {n.lower(): i for i, n in names.items()}
    if unknown := [n for n in out + back if n.lower() not in ids]:
        raise SystemExit("找不到球员：" + ", ".join(unknown))
    out, back = {ids[n.lower()] for n in out}, {ids[n.lower()] for n in back}
    day = games[games.game_date == date]
    if day.empty:
        raise SystemExit(f"{date:%Y-%m-%d} 没有比赛")
    try:
        hurt, official = feeds.injured(), feeds.starters(date)
    except (OSError, ValueError, KeyError) as e:
        print(f"警告：拿不到首发和伤停（{e!r}），改用上一场名单")
        hurt, official = set(), {}
    by_name = {feeds.plain(n): i for i, n in names.items()}
    five = {t: [by_name[feeds.plain(n)] for n in ns if feeds.plain(n) in by_name] for t, (ns, _) in official.items()}
    # 官方首发比伤停名单新；手动 --in/--out 最优先
    out |= hurt - back - {p for ps in five.values() for p in ps}
    (lines, taken), rows, lineups = board(date, "draftkings" if early else ev.SHARP), [], []
    fresh, old = taken and now - taken < timedelta(hours=1), behind(games, date)
    for g in day.itertuples():
        state.new_season(g.season)
        h, a = (team_lineup(state, t, out, back, five.get(t, ())) for t in (g.home_id, g.away_id))
        # ESPN 和赔率接口只有快船的写法不同
        key = tuple(n.replace("LA Clippers", "Los Angeles Clippers") for n in (g.away_display_name, g.home_display_name))
        rows.append({**nba.game_row(state, g, h, a), **extra.row(state, g, h, a),
                     **{c: lines.get(key, {}).get(c, np.nan) for c in ("home_point", "over_under", "home", "away", "over", "under")}})
        lineups.append((h, a))
    today, past = pd.DataFrame(rows), walk_forward(f)
    train, sds = f[f.season >= 2012], {}
    for kind in KINDS:
        today[kind], sds[kind] = score_model(train, today, kind)
    priced = today.home_point.notna().to_numpy()
    edges = {k: edge_model(past.dropna(subset=["home_point", "over_under"]), today[priced], k) for k in KINDS} if priced.any() and not early else {}
    print("数据截至", f.date.max().date(), "；--out/--in 可以手动改名单")
    picks, stamp = [], datetime.now(timezone.utc).isoformat(timespec="seconds")
    if priced.any() and not fresh:
        print("注意：盘口快照超过 1 小时，只显示不记录，先运行 python ev.py snap basketball_nba")
    for i, g in enumerate(day.itertuples()):
        m, t = today.margin[i], today.total[i]
        print(f"\n{g.away_display_name} {(t - m) / 2:.1f} @ {g.home_display_name} {(t + m) / 2:.1f}"
              f"   主队让分 {-m:+.1f}  总分 {t:.1f}  主队胜率 {NormalDist().cdf(m / sds['margin']):.0%}")
        if {g.home_id, g.away_id} & old:
            print("    上一场的赛果还没进数据，这场先不出信号")
        elif priced[i] and early:
            for kind in KINDS:
                gap = today[kind][i] - market(today, kind)[i]
                side = ("home" if gap > 0 else "away") if kind == "margin" else ("over" if gap > 0 else "under")
                line = today.home_point[i] if kind == "margin" else today.over_under[i]
                chosen = abs(gap) >= OPEN_GAP
                label = {"home": g.home_display_name, "away": g.away_display_name, "over": "大", "under": "小"}[side]
                shown = f"{line if side == 'home' else -line:+g}" if kind == "margin" else f"{line:g}"
                print(f"    {'★' if chosen else ' '} DraftKings {label} {shown}，赔率 {today[side][i]:.3f}，模型差 {abs(gap):.1f} 分")
                if fresh:
                    picks.append([stamp, g.game_id, g.start.isoformat(), "open", kind, line, round(gap, 3), int(chosen), today[side][i]])
        elif priced[i]:
            print(f"    Pinnacle 主队让分 {today.home_point[i]:+g}  总分 {today.over_under[i]:g}")
            for kind, (edge, limit, sd) in edges.items():
                e = edge[priced[:i].sum()]
                side = (g.home_display_name if e > 0 else g.away_display_name) if kind == "margin" else ("大" if e > 0 else "小")
                line = today.home_point[i] * (1 if e > 0 else -1) if kind == "margin" else today.over_under[i]
                win, chosen = NormalDist().cdf(abs(e) / sd), abs(e) >= limit
                print(f"    {'★' if chosen else ' '} {side} {line:{'+g' if kind == 'margin' else 'g'}}：预计胜率 {win:.1%}，赔率高于 {1 / win:.3f} 才有正 EV")
                side = ("home" if e > 0 else "away") if kind == "margin" else ("over" if e > 0 else "under")
                if fresh:
                    picks.append([stamp, g.game_id, g.start.isoformat(), "close", kind,
                                  today.home_point[i] if kind == "margin" else line, round(e, 3), int(chosen), today[side][i]])
        for t_id, team, lineup in zip((g.home_id, g.away_id), (g.home_display_name, g.away_display_name), lineups[i]):
            here = dict(lineup)
            absent = "、".join(names[p] for p, x in state.last_lineup[t_id].items() if p not in here and x >= 15)
            status = {None: "上一场", True: "已确认", False: "预计"}[official[t_id][1] if five.get(t_id) else None]
            print(f"    {team} 首发（{status}） {'、'.join(names[p] for p, s in lineup if s)}" + (f"；算作缺阵 {absent}" if absent else ""))
    if picks:
        pd.DataFrame(picks, columns=PICK_COLUMNS).to_csv(
            PICKS, mode="a", header=not PICKS.exists(), index=False)


def grade():
    if not PICKS.exists():
        raise SystemExit("还没有预测记录，先运行 predict")
    p = pd.read_csv(PICKS)
    p = p[pd.to_datetime(p.made_at) < pd.to_datetime(p.start)]
    # 早盘按第一次出信号的价格算，临场按开赛前最后一次算
    p = pd.concat([p[(p.rule == "open") & (p.chosen == 1)].drop_duplicates(["game_id", "kind"]),
                   p[p.rule == "close"].drop_duplicates(["game_id", "kind"], keep="last").query("chosen == 1")])
    games = nba.load()[0]
    p = p.merge(games[games.status_type_completed.eq(True)][["game_id", "home_score", "away_score"]], on="game_id")
    if p.empty:
        raise SystemExit("还没有已出赛果的 ★ 记录")
    p = p.merge(pd.read_csv(prices.FILE)[["game_id", "dk_close_spread", "dk_close_total"]], on="game_id", how="left")
    for (rule, kind), q in p.groupby(["rule", "kind"]):
        sign = -1 if kind == "margin" else 1
        beat, side = actual(q, kind) - sign * q.line.to_numpy(), np.sign(q.edge.to_numpy())
        back = np.where(beat == 0, 0, np.where(np.sign(beat) == side, q.odds - 1, -1))
        clv = side * sign * (q["dk_close_spread" if kind == "margin" else "dk_close_total"] - q.line)
        print(f"{'早盘' if rule == 'open' else '临场'} {KINDS[kind][0]}：{len(q)} 注，回报 {np.nanmean(back):+.1%}，"
              f"平均比收盘好 {clv.mean():+.2f} 分")
    print("满 500 注且比收盘好的分数稳定为正，才考虑上真钱。")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument("command", choices=["update", "prices", "profit", "mine", "backtest", "predict", "grade"])
    cli.add_argument("when", nargs="?", help="predict 用日期，prices 和 profit 用赛季")
    cli.add_argument("--out", default="")
    cli.add_argument("--in", dest="back", default="")
    cli.add_argument("--last-lineup", action="store_true", help="回测时假装不知道当天首发，只用上一场名单")
    args = cli.parse_args()
    split = lambda text: [n.strip() for n in text.split(",") if n.strip()]
    if args.command == "predict":
        predict(pd.Timestamp(args.when or f"{datetime.now(ET):%Y-%m-%d}"), split(args.out), split(args.back))
    elif args.command == "prices":
        prices.update(int(args.when or 2027))
    elif args.command == "profit":
        stale = factors.table(lineups=False)[0]
        profit(factors.table()[0], stale, int(args.when or 2027))
        open_strategy(stale)
    elif args.command == "mine":
        factors.show(factors.table()[0])
    elif args.command == "backtest":
        backtest(factors.table(lineups=not args.last_lineup)[0])
    else:
        {"update": nba.update, "grade": grade}[args.command]()
