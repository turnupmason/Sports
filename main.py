"""NBA 预测。用法：
  python main.py update     下载或更新比赛数据
  python main.py mine       因子挖掘报告
  python main.py backtest [--last-lineup]
                            逐赛季向前回测，和收盘盘口比；--last-lineup 假装不知道当天首发
  python main.py predict [2026-12-25] [--out "球员,球员"] [--in "球员"]
                            预测当天比分并记进 data/picks.csv。默认名单和上一场相同，伤停用 --out/--in 改
  python main.py grade      用真实赛果给 data/picks.csv 打分
"""
import argparse
from datetime import datetime, timezone
from statistics import NormalDist
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import ev
import factors
import nba

ET = ZoneInfo("America/New_York")
PICKS = ev.DATA / "picks.csv"
KINDS = {"margin": ("分差", "差:", 0.95), "total": ("总分", "和:", 0.85)}
TOP = 0.25  # 只看预计偏差最大的四分之一


def ridge():
    return make_pipeline(StandardScaler(), RidgeCV(np.logspace(1, 5, 17)))


def factor_columns(f, prefix):
    return f[[c for c in f if c.startswith((prefix, "场:"))]].to_numpy(float)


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


def pinnacle(date):
    """最近一次快照里 Pinnacle 的盘口：{(客队, 主队): (主队让分, 总分)}。"""
    if not list((ev.DATA / "basketball_nba").glob("*.json.gz")):
        return {}
    *_, last = ev.load("basketball_nba")
    out = {}
    for g in last["games"]:
        if ev.when(g["commence_time"]).astimezone(ET).date() != date.date():
            continue
        fair = ev.fair_lines(g)
        home = [pt for n, pt in fair.get("spreads", {}) if n == g["home_team"]]
        total = [pt for _, pt in fair.get("totals", {})]
        if home and total:
            out[g["away_team"], g["home_team"]] = home[0], total[0]
    return out


def team_lineup(state, team, out, back):
    """上一场的名单，去掉 out、加上 back；首发不足五人时按上场时间补。"""
    lineup = {p: s for p, s in state.last_names[team] if p not in out}
    lineup |= {p: state.p_start[p] > 0.5 for p in back if p in state.last_lineup[team] and p not in lineup}
    for p in sorted(lineup, key=lambda p: -state.p_exp[p]):
        if sum(lineup.values()) < 5:
            lineup[p] = True
    return list(lineup.items())


def predict(date, out, back):
    f, state, extra, (games, box, _) = factors.table(until=date)
    names = (box.dropna(subset="athlete_display_name").drop_duplicates("athlete_id", keep="last")
             .set_index("athlete_id").athlete_display_name)
    ids = {n.lower(): i for i, n in names.items()}
    if unknown := [n for n in out + back if n.lower() not in ids]:
        raise SystemExit("找不到球员：" + ", ".join(unknown))
    out, back = {ids[n.lower()] for n in out}, {ids[n.lower()] for n in back}
    day = games[games.game_date == date]
    if day.empty:
        raise SystemExit(f"{date:%Y-%m-%d} 没有比赛")
    lines, rows, lineups = pinnacle(date), [], []
    for g in day.itertuples():
        state.new_season(g.season)
        h, a = (team_lineup(state, t, out, back) for t in (g.home_id, g.away_id))
        # ESPN 和赔率接口只有快船的写法不同
        key = tuple(n.replace("LA Clippers", "Los Angeles Clippers") for n in (g.away_display_name, g.home_display_name))
        rows.append({**nba.game_row(state, g, h, a), **extra.row(state, g, h, a),
                     **dict(zip(("home_point", "over_under"), lines.get(key, (np.nan, np.nan))))})
        lineups.append((h, a))
    today, past = pd.DataFrame(rows), walk_forward(f)
    train, sds = f[f.season >= 2012], {}
    for kind in KINDS:
        today[kind], sds[kind] = score_model(train, today, kind)
    priced = today.home_point.notna().to_numpy()
    edges = {k: edge_model(past.dropna(subset=["home_point", "over_under"]), today[priced], k) for k in KINDS} if priced.any() else {}
    print("数据截至", f.date.max().date(), "；下面的首发是上一场的，和今天不同就用 --out/--in 改")
    picks, n = [], 0
    for i, g in enumerate(day.itertuples()):
        m, t = today.margin[i], today.total[i]
        print(f"\n{g.away_display_name} {(t - m) / 2:.1f} @ {g.home_display_name} {(t + m) / 2:.1f}"
              f"   主队让分 {-m:+.1f}  总分 {t:.1f}  主队胜率 {NormalDist().cdf(m / sds['margin']):.0%}")
        if priced[i]:
            print(f"    Pinnacle 主队让分 {today.home_point[i]:+g}  总分 {today.over_under[i]:g}")
            for kind, (edge, limit, sd) in edges.items():
                e = edge[n]
                side = (g.home_display_name if e > 0 else g.away_display_name) if kind == "margin" else ("大" if e > 0 else "小")
                line = today.home_point[i] * (1 if e > 0 else -1) if kind == "margin" else today.over_under[i]
                win, chosen = NormalDist().cdf(abs(e) / sd), abs(e) >= limit
                print(f"    {'★' if chosen else ' '} {side} {line:{'+g' if kind == 'margin' else 'g'}}：预计胜率 {win:.1%}，赔率高于 {1 / win:.3f} 才有正 EV")
                picks.append([datetime.now(timezone.utc).isoformat(timespec="seconds"), g.game_id, g.start.isoformat(), kind,
                              today.home_point[i] if kind == "margin" else line, round(e, 3), int(chosen)])
            n += 1
        for t_id, team, lineup in zip((g.home_id, g.away_id), (g.home_display_name, g.away_display_name), lineups[i]):
            here = dict(lineup)
            absent = "、".join(names[p] for p, x in state.last_lineup[t_id].items() if p not in here and x >= 15)
            print(f"    {team} 首发 {'、'.join(names[p] for p, s in lineup if s)}" + (f"；算作缺阵 {absent}" if absent else ""))
    if picks:
        pd.DataFrame(picks, columns=["made_at", "game_id", "start", "kind", "line", "edge", "chosen"]).to_csv(
            PICKS, mode="a", header=not PICKS.exists(), index=False)


def grade():
    if not PICKS.exists():
        raise SystemExit("还没有预测记录，先运行 predict")
    p = pd.read_csv(PICKS)
    # 同一场改过名单会有多条，只认开赛前最后一条
    p = p[pd.to_datetime(p.made_at) < pd.to_datetime(p.start)].drop_duplicates(["game_id", "kind"], keep="last")
    games = nba.load()[0]
    p = p.merge(games[games.status_type_completed.eq(True)][["game_id", "home_score", "away_score"]], on="game_id")
    if p.empty:
        raise SystemExit("记录的比赛还没有赛果，先运行 update")
    for kind, (name, *_) in KINDS.items():
        q = p[p.kind == kind]
        beat = actual(q, kind) - (-q.line if kind == "margin" else q.line).to_numpy()
        for label, c in (("全部", np.ones(len(q), bool)), ("★", (q.chosen == 1).to_numpy())):
            if (c & (beat != 0)).any():
                print(name, label, rate(q.edge.to_numpy()[c], beat[c]))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument("command", choices=["update", "mine", "backtest", "predict", "grade"])
    cli.add_argument("date", nargs="?", default=f"{datetime.now(ET):%Y-%m-%d}")
    cli.add_argument("--out", default="")
    cli.add_argument("--in", dest="back", default="")
    cli.add_argument("--last-lineup", action="store_true", help="回测时假装不知道当天首发，只用上一场名单")
    args = cli.parse_args()
    split = lambda text: [n.strip() for n in text.split(",") if n.strip()]
    if args.command == "predict":
        predict(pd.Timestamp(args.date), split(args.out), split(args.back))
    elif args.command == "mine":
        factors.show(factors.table()[0])
    elif args.command == "backtest":
        backtest(factors.table(lineups=not args.last_lineup)[0])
    else:
        {"update": nba.update, "grade": grade}[args.command]()
