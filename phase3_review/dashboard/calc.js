// 看板的全部算法。图、表、导出都用 run() 的同一个结果；thin() 只管画图，算完才用。
// 先截日收益 → 本金重新从 10,000 开始 → 逐日复利 → 逐日算新高和回撤 → 最后才为画图减点。
const MONEY = 10000;
function pick(dates, a, b) {
  const i = dates.findIndex(d => d >= a);
  let j = dates.length - 1;
  while (j >= 0 && dates[j] > b) j--;
  return i < 0 || j < i ? null : [i, j + 1];
}
function run(r, rf, [i, j]) {
  let e = MONEY, top = MONEY, mdd = 0, under = 0, longest = 0, worst = 0, s = 0, s2 = 0;
  const nav = [], dd = [], n = j - i;
  for (let k = i; k < j; k++) {
    e *= 1 + r[k];
    if (e >= top) { top = e; under = 0; } else { under++; }
    longest = Math.max(longest, under);
    const d = 1 - e / top;
    mdd = Math.max(mdd, d);
    worst = Math.min(worst, r[k]);
    const x = r[k] - rf[k];
    s += x; s2 += x * x;
    nav.push(e); dd.push(d);
  }
  const m = s / n, sd = Math.sqrt((s2 - n * m * m) / (n - 1));
  return { nav, dd, days: n, end: e, total: e / MONEY - 1, annual: Math.pow(e / MONEY, 252 / n) - 1, mdd, worst, longest, sharpe: m / sd * Math.sqrt(252) };
}
// 每一小段留最高和最低两个点，峰谷不会丢
function thin(y, max = 700) {
  const n = y.length;
  if (n <= max) return y.map((_, k) => k);
  const step = n / (max / 2), keep = new Set([0, n - 1]);
  for (let b = 0; b < max / 2; b++) {
    let lo = Math.floor(b * step), hi = lo;
    for (let k = lo; k < Math.min(n, Math.floor((b + 1) * step)); k++) { if (y[k] < y[lo]) lo = k; if (y[k] > y[hi]) hi = k; }
    keep.add(lo); keep.add(hi);
  }
  return [...keep].sort((p, q) => p - q);
}
if (typeof module !== 'undefined') module.exports = { MONEY, pick, run, thin };
