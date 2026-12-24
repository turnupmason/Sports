"""可执行性_全部结果.xlsx、逐日逐单明细.zip、输入输出清单.csv。约 20 秒。原始行情不放进去。"""
import hashlib
import re
import subprocess
import sys
import zipfile

from base import *  # noqa
from base import HERE, OUT, ROOT, VS, play

SKIP = {"s3_连续5天没券_全部", "s2_成立前逐单溯源"}  # 太长，放进 zip


def book():
    w = pd.ExcelWriter(HERE / "可执行性_全部结果.xlsx", engine="openpyxl")
    F = [f for f in sorted(OUT.glob("*.csv")) if f.stem not in SKIP]
    pd.DataFrame([(f.stem[:31], f"results/{f.name}") for f in F], columns=["表", "来自"]).to_excel(w, sheet_name="目录", index=False)
    for f in F:
        d, n = pd.read_csv(f), re.sub(r"[\\/*?:\[\]]", " ", f.stem)[:31]
        d.to_excel(w, sheet_name=n, index=False, freeze_panes=(1, 1))
        for i, c in enumerate(d.columns):
            w.sheets[n].column_dimensions[w.sheets[n].cell(1, i + 1).column_letter].width = min(max(len(str(c)) * 2, *(len(str(x)) for x in d[c].head(30)), 9) + 1, 46)
    w.close()


def detail():
    with zipfile.ZipFile(HERE / "逐日逐单明细.zip", "w", zipfile.ZIP_DEFLATED) as z:
        put = lambda n, d, **k: z.writestr(n + ".csv", "\ufeff" + d.to_csv(float_format="%.8g", **k))
        for f, n in (("ledger_daily", "逐日账本_四个版本"), ("bench_daily", "逐日收益_对照拿法"), ("s2_daily", "逐日收益_换成真能买的"), ("s3_daily", "逐日收益_做空场景"), ("s4_daily", "逐日收益_成交场景")):
            put(n, pd.read_parquet(OUT / f"{f}.parquet"))
        for v in VS:
            put(f"逐单_{v}", play(v, log=True)[2], index=False)
        D = pd.read_parquet(OUT / "s4_逐单报价.parquet")  # 只放由报价算出的成本，不放买一卖一原价
        put("逐单_真实报价算出的成本", D, index=False)
        put("逐条_随机没券", pd.read_parquet(OUT / "s3_随机没券_全部.parquet"), index=False)
        for s in SKIP:
            z.write(OUT / f"{s}.csv", f"{s}.csv")


def listing():
    old = set(json.loads((HERE / "config/指纹.json").read_text()))
    IN = [(("输入", "行情缓存，不进仓库" if k.startswith("cache/") else "旧文件，只读"), ROOT / k) for k in old] + [(("输入", "本轮取的报价、逐笔，不进仓库"), ROOT / f"cache/us/exec/{n}") for n in ("quotes.csv", "trades.jsonl")] + [(("输入", "旧复核的报价"), ROOT / "cache/us/phase3_review_quotes.csv")]
    git = subprocess.run(["git", "-c", "core.quotepath=off", "ls-files", "-co", "--exclude-standard", "exec_review"], cwd=ROOT, capture_output=True, text=True).stdout.split("\n")
    G = [(("代码" if p.endswith((".py", ".sh", ".diff")) else "配置" if "/config/" in p else "输出", ""), ROOT / p) for p in sorted(git) if p and (ROOT / p).is_file() and not p.endswith("输入输出清单.csv")]
    pd.DataFrame([(a, b, str(p.relative_to(ROOT)), p.stat().st_size, hashlib.sha256(p.read_bytes()).hexdigest()) for (a, b), p in IN + G if p.exists()], columns=["类", "说明", "文件", "字节", "sha256"]).drop_duplicates("文件").to_csv(HERE / "输入输出清单.csv", index=False, encoding="utf-8-sig")
    v = {m.__name__: m.__version__ for m in (np, pd, __import__("numba"), __import__("matplotlib"), __import__("pyarrow"))} | {"python": sys.version.split()[0]}
    rev = subprocess.run(["git", "log", "--format=%h %cI %s", "-1", "--", "exec_review/config/登记.json"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    (HERE / "config/环境.json").write_text(json.dumps({"依赖版本": v, "登记提交": rev, "行情截止": "2026-12-22 收盘", "交易日历": "纽约时间，2,740 个交易日，半日市 13:00 收", "复权": "价格不复权，用当天真实价；拆股那天换股数", "分红": "除息日按持股记现金", "借款": "6.75% 一年，按 360 天", "短债": "SGOV，成立前 BIL 折算", "手数": "整股", "成本": "登记文件“4 撮合”各口径", "种子": REG["种子"], "资金": REG["本金"]}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    book(); detail(); listing()
    print({p.name: f"{p.stat().st_size / 1e6:.1f} MB" for p in HERE.glob("*.*")})
