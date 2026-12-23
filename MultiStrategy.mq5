// 规则和 ea.py、fast.py 一致，净仓位合并下单：
// 默认是美国版：只做外汇快线，2 倍仓位。Symbols 和 CarryPairs 都留空
// HoldOnly=true   只做多股指和黄金，按波动控制仓位
// HoldOnly=false  填了 Symbols 和 CarryPairs 就是三合一：外汇快线（5 分钟线，树模型和深度学习平均）、外汇利差、做多股指和黄金，各占三分之一风险
// 没有马丁、网格和亏损加仓。默认只在模拟账户运行。
#include <Trade/Trade.mqh>
#include "Model.mqh"

input bool   HoldOnly    = false;
input string Symbols     = "";     // 做多的股指和黄金，比如 US100,JP225,XAUUSD。美国平台没有，留空
input string CarryPairs  = "";     // 三合一才填：EURUSD,GBPUSD,AUDUSD,NZDUSD,USDJPY,USDCHF,USDCAD,USDNOK,USDSEK,USDMXN,USDZAR
input string Suffix      = "";     // 外汇品种名的后缀，比如 .a
input double FeePerSide  = 0.00003;// 每边佣金加滑点，占名义本金
input double TargetVol   = 0.20;   // 仓位大小。只做快线时 0.10 是 1 倍仓位，0.20 是 2 倍；三合一用 0.10
input double MaxGross    = 6.0;    // 慢线总敞口上限，本金倍数
input double MaxDrawdown = 0.15;   // 从最高净值回撤到这里就全平并停机
input double StopSigmas  = 10.0;   // 每笔灾难止损，距离为日波动的倍数
input int    TradeHour   = 12;     // 平台时间几点以后调慢线
input bool   AllowReal   = false;  // 模拟盘验证前不要打开
input long   Magic       = 20261222;

#define MAXS 24
#define BARS 253
#define FAST 10
#define ROWS 20000
#define INPUTS 35
CTrade trade;
string names[MAXS];
bool   isFx[MAXS], isSlow[MAXS], stale[MAXS]; // stale：目标变了，还没调到位
int    fastId[MAXS];
double side[MAXS], carry[MAXS], vol[MAXS], goal[MAXS], ret[BARS][MAXS], decay[BARS];
int    count = 0, rows = 0;
long   lastBar = 0;
string KEY;
const string FASTPAIRS[FAST] = {"EURUSD","GBPUSD","USDJPY","AUDUSD","USDCAD","USDCHF","NZDUSD","EURJPY","GBPJPY","EURGBP"}; // 顺序和模型一致
const string MONEY = "USD EUR GBP JPY AUD CAD CHF NZD";
double mid[FAST][ROWS], hi[FAST][ROWS], lo[FAST][ROWS], open_[FAST], spread_[FAST], fastVol[FAST];
bool   present[FAST];
float  x_[INPUTS];

int Find(string s)
{
   for(int i = 0; i < count; i++) if(names[i] == s) return i;
   if(count >= MAXS || !SymbolSelect(s, true)) { Print("品种不可用或太多：", s); return -1; }
   string base = SymbolInfoString(s, SYMBOL_CURRENCY_BASE), quote = SymbolInfoString(s, SYMBOL_CURRENCY_PROFIT);
   isFx[count] = base != quote && StringFind("USD EUR GBP AUD NZD JPY CHF CAD NOK SEK MXN ZAR", base) >= 0;
   side[count] = isFx[count] && base == "USD" ? -1.0 : 1.0; // USDJPY 做多是看空外币
   isSlow[count] = false;
   stale[count] = true;
   fastId[count] = -1;
   vol[count] = 0;
   names[count] = s;
   return count++;
}

bool AddSlow(string list, string tail)
{
   string rest = list + ",";
   while(StringFind(rest, ",") >= 0)
   {
      int at = StringFind(rest, ",");
      string s = StringSubstr(rest, 0, at);
      rest = StringSubstr(rest, at + 1);
      if(s == "") continue;
      int i = Find(s + tail);
      if(i < 0) return false;
      isSlow[i] = true;
   }
   return true;
}

int OnInit()
{
   if(!AllowReal && AccountInfoInteger(ACCOUNT_TRADE_MODE) == ACCOUNT_TRADE_MODE_REAL)
   {
      Print("真实账户，EA 不运行。先在模拟账户验证。");
      return INIT_FAILED;
   }
   count = 0;
   lastBar = 0;
   if(!AddSlow(Symbols, "")) return INIT_FAILED;
   if(!HoldOnly)
   {
      if(!AddSlow(CarryPairs, Suffix)) return INIT_FAILED;
      for(int j = 0; j < FAST; j++)
      {
         int i = Find(FASTPAIRS[j] + Suffix);
         if(i < 0) return INIT_FAILED;
         fastId[i] = j;
      }
   }
   double sum = 0;
   for(int t = 0; t < BARS - 1; t++) { decay[t] = MathPow(0.5, (BARS - 2 - t) / 30.0); sum += decay[t]; }
   for(int t = 0; t < BARS - 1; t++) decay[t] /= sum;
   KEY = "MS" + IntegerToString(Magic) + "_";
   trade.SetExpertMagicNumber(Magic);
   EventSetTimer(5);
   return INIT_SUCCEEDED;
}

void OnDeinit(const int reason) { EventKillTimer(); }

double Memory(string name, double fallback) { return GlobalVariableCheck(KEY + name) ? GlobalVariableGet(KEY + name) : fallback; }

void OnTimer()
{
   double equity = AccountInfoDouble(ACCOUNT_EQUITY);
   if(equity <= 0) return;
   double peak = MathMax(Memory("peak", equity), equity);
   GlobalVariableSet(KEY + "peak", peak);
   if(Memory("halt", 0) > 0 || equity < peak * (1 - MaxDrawdown))
   {
      if(Memory("halt", 0) == 0) Alert("回撤到上限，全部平仓并停机。删除全局变量 ", KEY, "halt 和 ", KEY, "peak 才能重启。");
      GlobalVariableSet(KEY + "halt", 1);
      GlobalVariableSet(KEY + "day", 0);
      for(int i = 0; i < count; i++)
      {
         GlobalVariableSet(KEY + "s_" + names[i], 0);
         GlobalVariableSet(KEY + "f_" + names[i], 0);
         Reduce(names[i], 0, 0);
      }
      return;
   }
   MqlDateTime now;
   TimeToStruct(TimeCurrent(), now);
   if(now.day_of_week == 0 || now.day_of_week == 6) return;
   long today = (long)TimeCurrent() / 86400;
   if(now.hour >= TradeHour && today - (long)Memory("day", 0) >= 7 && Targets()) // 每 7 个自然日（5 个交易日）调一次；数据不全下次再试
   {
      GlobalVariableSet(KEY + "day", (double)today);
      double band = 0;
      int slow = 0;
      for(int i = 0; i < count; i++) if(isSlow[i]) { band += 0.25 * MathAbs(goal[i]); slow++; }
      for(int i = 0; i < count; i++)
         if(isSlow[i])
         {
            if(MathAbs(goal[i] - Memory("s_" + names[i], 0)) > band / slow) GlobalVariableSet(KEY + "s_" + names[i], goal[i]);
            stale[i] = true;
         }
   }
   if(!HoldOnly) Quick();
   for(int i = 0; i < count; i++) if(stale[i] && Adjust(i, equity)) stale[i] = false;
}

//--- 外汇快线：每根 5 分钟线收盘后预测一次

long Sunday(int year, int month, int nth) // 当月第几个星期日，0 是最后一个
{
   MqlDateTime d;
   ZeroMemory(d);
   d.year = month == 12 && nth == 0 ? year + 1 : year;
   d.mon = nth > 0 ? month : month % 12 + 1;
   d.day = 1;
   long first = (long)StructToTime(d);
   int week = (int)((first / 86400 + 4) % 7);
   return first + 86400 * ((7 - week) % 7 + (nth > 0 ? 7 * (nth - 1) : -7));
}

int Year(long t) { MqlDateTime d; TimeToStruct((datetime)t, d); return d.year; }

long NewYork(long utc)
{
   int y = Year(utc);
   return utc - (utc >= Sunday(y, 3, 2) + 7 * 3600 && utc < Sunday(y, 11, 1) + 6 * 3600 ? 4 : 5) * 3600;
}

long London(long utc)
{
   int y = Year(utc);
   return utc + (utc >= Sunday(y, 3, 0) + 3600 && utc < Sunday(y, 10, 0) + 3600 ? 3600 : 0);
}

long ToUtc(long server)
{
   if(!MQLInfoInteger(MQL_TESTER)) return server - (long)MathRound((double)((long)TimeTradeServer() - (long)TimeGMT()) / 1800.0) * 1800;
   long ny = server - 7 * 3600; // 测试器不给格林尼治时间，按最常见的“纽约时间加 7 小时”平台算
   return NewYork(ny + 4 * 3600) == ny ? ny + 4 * 3600 : ny + 5 * 3600;
}

// 把 10 个货币对的 5 分钟线排到同一条时间轴，mid 缺口最多往前填 6 根。没有的填 0
bool LoadBars(long until)
{
   static MqlRates bar[ROWS];
   static long time[FAST][ROWS];
   static double m[FAST][ROWS], h[FAST][ROWS], l[FAST][ROWS];
   int n[FAST], at[FAST];
   long from = 0;
   for(int j = 0; j < FAST; j++)
   {
      string s = FASTPAIRS[j] + Suffix;
      int got = CopyRates(s, PERIOD_M5, 0, ROWS - 2000, bar);
      double point = SymbolInfoDouble(s, SYMBOL_POINT);
      n[j] = 0;
      at[j] = 0;
      for(int k = 0; k < got; k++)
      {
         if((long)bar[k].time >= until) break; // 还没走完的那根不用
         double half = bar[k].spread * point / 2;
         time[j][k] = (long)bar[k].time;
         m[j][k] = bar[k].close + half;
         h[j][k] = bar[k].high + half;
         l[j][k] = bar[k].low + half;
         open_[j] = bar[k].open;
         spread_[j] = 2 * half;
         n[j]++;
      }
      if(n[j] < 4000) { Print(s, " 的 5 分钟线不足，等平台下载历史"); return false; }
      from = MathMax(from, time[j][0]);
   }
   for(int j = 0; j < FAST; j++) while(at[j] < n[j] && time[j][at[j]] < from) at[j]++;
   int gap[FAST];
   for(int j = 0; j < FAST; j++) gap[j] = 0;
   rows = 0;
   while(rows < ROWS)
   {
      long next = 0;
      for(int j = 0; j < FAST; j++) if(at[j] < n[j] && (next == 0 || time[j][at[j]] < next)) next = time[j][at[j]];
      if(next == 0) break;
      for(int j = 0; j < FAST; j++)
      {
         present[j] = at[j] < n[j] && time[j][at[j]] == next;
         if(present[j])
         {
            mid[j][rows] = m[j][at[j]]; hi[j][rows] = h[j][at[j]]; lo[j][rows] = l[j][at[j]];
            at[j]++;
            gap[j] = 0;
         }
         else
         {
            mid[j][rows] = rows > 0 && ++gap[j] <= 6 ? mid[j][rows - 1] : 0;
            hi[j][rows] = 0; lo[j][rows] = 0;
         }
      }
      lastBar = next;
      rows++;
   }
   for(int j = 0; j < FAST; j++) if(at[j] < n[j]) { Print("5 分钟线时间轴太长"); return false; }
   return rows > 4000;
}

double Move(int j, int t, int k) { return t - k >= 0 && mid[j][t] > 0 && mid[j][t - k] > 0 ? MathLog(mid[j][t] / mid[j][t - k]) : EMPTY_VALUE; }

double SlowVol(int j) // 半衰期 2000 根的指数加权标准差，和 pandas 的 ewm().std() 一样
{
   double keep = MathPow(0.5, 1.0 / 2000), w = 0, w2 = 0, mean = 0, cov = 0;
   int seen = 0;
   for(int t = 1; t < rows; t++)
   {
      double s = Move(j, t, 1);
      w *= keep; w2 *= keep * keep;
      if(s == EMPTY_VALUE) continue;
      double old = mean, all = w + 1;
      mean = (w * mean + s) / all;
      cov = (w * (cov + (old - mean) * (old - mean)) + (s - mean) * (s - mean)) / all;
      w = all; w2 += 1; seen++;
   }
   return seen >= 2000 && w * w > w2 ? MathSqrt(cov * w * w / (w * w - w2)) : 0;
}

double ShortVol(int j, int window, int need)
{
   double sum = 0, square = 0;
   int seen = 0;
   for(int t = rows - window; t < rows; t++)
   {
      double s = Move(j, t, 1);
      if(s == EMPTY_VALUE) continue;
      sum += s; square += s * s; seen++;
   }
   return seen >= need ? MathSqrt(MathMax(0, (square - sum * sum / seen) / (seen - 1))) : EMPTY_VALUE;
}

bool Features(int j, long utc) // 顺序和 fast.py 的 features 一致
{
   int spans[10] = {1, 2, 3, 6, 12, 24, 48, 96, 288, 1440}, wide[5] = {1, 3, 12, 48, 288}, last = rows - 1, f = 0;
   double v = SlowVol(j);
   fastVol[j] = v;
   if(!present[j] || v <= 0) return false;
   for(int k = 0; k < 10; k++)
   {
      double move = Move(j, last, spans[k]);
      if(move == EMPTY_VALUE) return false;
      x_[f++] = (float)(move / (v * MathSqrt(spans[k])));
   }
   int a = StringFind(MONEY, StringSubstr(FASTPAIRS[j], 0, 3)) / 4, b = StringFind(MONEY, StringSubstr(FASTPAIRS[j], 3, 3)) / 4;
   for(int k = 0; k < 5; k++)
   {
      double base = 0, quote = 0, unit = v * MathSqrt(wide[k]);
      for(int p = 0; p < FAST; p++)
      {
         double move = Move(p, last, wide[k]);
         if(move == EMPTY_VALUE) continue;
         base += SPLIT[a][p] * move;
         quote += SPLIT[b][p] * move;
      }
      x_[f++] = (float)(base / unit);
      x_[f++] = (float)(quote / unit);
      x_[f++] = (float)((Move(j, last, wide[k]) - base + quote) / unit);
   }
   long ny = NewYork(utc);
   x_[f++] = (float)(ny % 86400 / 60);
   x_[f++] = (float)(London(utc) % 86400 / 60);
   x_[f++] = (float)((utc + 9 * 3600) % 86400 / 60);
   x_[f++] = (float)((ny / 86400 + 3) % 7); // 星期一是 0
   double hour = ShortVol(j, 12, 6), half = ShortVol(j, 144, 50), top = 0, low = 0;
   int seen = 0;
   for(int t = rows - 288; t < rows; t++)
      if(hi[j][t] > 0)
      {
         top = MathMax(top, hi[j][t]);
         low = seen == 0 ? lo[j][t] : MathMin(low, lo[j][t]);
         seen++;
      }
   if(hour == EMPTY_VALUE || half == EMPTY_VALUE || seen < 100 || top <= low) return false;
   x_[f++] = (float)(hour / v);
   x_[f++] = (float)(half / v);
   x_[f++] = (float)((mid[j][last] - low) / (top - low));
   x_[f++] = (float)(spread_[j] / mid[j][last] / v);
   x_[f++] = (float)(a == 0 ? 1 : b == 0 ? -1 : 0);
   x_[f++] = (float)j;
   return true;
}

double Net() // 表格网络：49 个输入，128、64 两层，4 个输出取平均
{
   const int size[4] = {49, 128, 64, 4};
   double in[128], out[128], total = 0;
   int at = 0;
   for(int n = 0; n < NETS; n++)
   {
      double turn = 2 * M_PI * x_[25] / 1440;
      for(int i = 0; i < INPUTS; i++) in[i] = MathMax(-5.0, MathMin(5.0, (x_[i] - MEAN[i]) / STD[i]));
      in[35] = MathSin(turn); in[36] = MathCos(turn); in[37] = MathSin(2 * turn); in[38] = MathCos(2 * turn);
      for(int i = 0; i < FAST; i++) in[39 + i] = i == (int)x_[34] ? 1 : 0;
      for(int layer = 0; layer < 3; layer++)
      {
         int from = size[layer], to = size[layer + 1];
         for(int o = 0; o < to; o++)
         {
            out[o] = WEIGHT[at + from * to + o];
            for(int i = 0; i < from; i++) out[o] += in[i] * WEIGHT[at + i * to + o];
         }
         at += (from + 1) * to;
         for(int o = 0; o < to; o++) in[o] = layer < 2 ? MathMax(0.0, out[o]) : out[o];
      }
      for(int o = 0; o < 4; o++) total += in[o] / 4 / NETS;
   }
   return total;
}

double Predict() // 树模型和网络平均，再对四个时长平均，单位是对应时长的波动
{
   double sum = 0;
   for(int m = 0; m < MODELS; m++)
   {
      sum += BASE[m];
      for(int t = m * TREES; t < (m + 1) * TREES; t++)
      {
         int k = START[t];
         while(FEATURE[k] != 255) k += x_[FEATURE[k]] <= VALUE[k] ? 1 : SKIP[k];
         sum += VALUE[k];
      }
   }
   return (sum / MODELS + Net()) / 2;
}

void Quick()
{
   long until = (long)TimeCurrent() / 300 * 300;
   if(until - 300 <= lastBar) return;
   if(!LoadBars(until)) return;
   if(lastBar < until - 300) { lastBar = until - 300; return; } // 刚开市或停盘，最新一根还没有
   long utc = ToUtc(lastBar);
   int ny = (int)(NewYork(utc) % 86400 / 60);
   if(ny >= 985 && ny < 1110) return; // 换日前后点差大，不动仓位
   for(int i = 0; i < count; i++)
   {
      int j = fastId[i];
      double ask = SymbolInfoDouble(names[i], SYMBOL_ASK), bid = SymbolInfoDouble(names[i], SYMBOL_BID);
      if(j < 0 || ask <= 0 || bid <= 0 || !Features(j, utc)) continue;
      double expect = Predict() * fastVol[j] * MathSqrt(24.0), cost = (ask - bid) / bid + 2 * FeePerSide;
      double have = Memory("f_" + names[i], 0), want = have;
      if(MathAbs(expect) > 2 * cost) { if(have * expect <= 0) want = (expect > 0 ? 1 : -1) * MathMin(0.002 / (fastVol[j] * MathSqrt(288.0)), 1.0) * TargetVol / 0.10; }
      else if(have * expect < 0) want = 0;
      if(want == have) continue;
      GlobalVariableSet(KEY + "f_" + names[i], want);
      stale[i] = true;
   }
}

//--- 慢线：每周算一次

// 从平台的隔夜利息算做多一年净收多少，占名义本金的比例。多空相减再除以二，抵掉平台加价
double YearlyCarry(string s, double price)
{
   double gain = (SymbolInfoDouble(s, SYMBOL_SWAP_LONG) - SymbolInfoDouble(s, SYMBOL_SWAP_SHORT)) / 2;
   long mode = SymbolInfoInteger(s, SYMBOL_SWAP_MODE);
   if(mode == SYMBOL_SWAP_MODE_POINTS) return gain * SymbolInfoDouble(s, SYMBOL_POINT) / price * 365;
   if(mode == SYMBOL_SWAP_MODE_INTEREST_CURRENT || mode == SYMBOL_SWAP_MODE_INTEREST_OPEN) return gain / 100;
   if(mode == SYMBOL_SWAP_MODE_CURRENCY_DEPOSIT) return gain * 365 / Notional(s, price);
   Print(s, " 的隔夜利息格式不支持，利差按 0 算");
   return 0;
}

double Notional(string s, double price) // 1 手的名义本金，账户货币
{
   double tick = SymbolInfoDouble(s, SYMBOL_TRADE_TICK_SIZE);
   return tick > 0 ? SymbolInfoDouble(s, SYMBOL_TRADE_TICK_VALUE) / tick * price : 0;
}

double Risk(const double &w[]) // 这组仓位过去的日波动
{
   double total = 0;
   for(int t = 0; t < BARS - 1; t++)
   {
      double day = 0;
      for(int i = 0; i < count; i++) day += w[i] * ret[t][i];
      total += decay[t] * day * day;
   }
   return MathSqrt(total);
}

double Clip(double x) { return MathMax(-1.0, MathMin(1.0, x / 2)); }

bool DayVol(int i)
{
   static double close[BARS];
   if(CopyClose(names[i], PERIOD_D1, 1, BARS, close) != BARS) { Print(names[i], " 日线不足"); return false; }
   double total = 0;
   for(int t = 0; t < BARS - 1; t++)
   {
      if(close[t] <= 0 || close[t + 1] <= 0) return false;
      ret[t][i] = MathLog(close[t + 1] / close[t]);
      total += decay[t] * ret[t][i] * ret[t][i];
   }
   vol[i] = MathSqrt(total);
   carry[i] = isFx[i] ? side[i] * YearlyCarry(names[i], close[BARS - 1]) : 0;
   return vol[i] > 0;
}

bool Targets()
{
   static double w[MAXS];
   int fx = 0;
   for(int i = 0; i < count; i++)
   {
      // shortcut: 各品种按根数对齐，假日不同会错开一两天，影响只在组合波动的估计上
      if(isSlow[i] && !DayVol(i)) return false;
      if(isSlow[i] && isFx[i]) fx++;
      if(!isSlow[i]) for(int t = 0; t < BARS - 1; t++) ret[t][i] = 0;
      goal[i] = 0;
   }
   for(int s = 0; s < 2; s++) // 外汇利差；做多股指和黄金
   {
      for(int i = 0; i < count; i++)
      {
         w[i] = 0;
         if(!isSlow[i] || isFx[i] != (s == 0)) continue;
         double signal = 1;
         if(s == 0)
         {
            double rank = 0.5;
            for(int j = 0; j < count; j++)
               if(isSlow[j] && isFx[j]) rank += carry[j] < carry[i] ? 1.0 : (carry[j] == carry[i] ? 0.5 : 0.0);
            signal = side[i] * ((rank - (fx + 1) / 2.0) / (fx / 2.0) + Clip(carry[i] * 50)) / 2;
         }
         w[i] = signal / vol[i];
      }
      double r = Risk(w);
      if(r > 0) for(int i = 0; i < count; i++) goal[i] += w[i] * TargetVol / MathSqrt(252.0) / r * (HoldOnly ? 1.0 : MathSqrt(1.0 / 3));
   }
   double gross = 0;
   for(int i = 0; i < count; i++) gross += MathAbs(goal[i]);
   if(gross > MaxGross) for(int i = 0; i < count; i++) goal[i] *= MaxGross / gross;
   return gross > 0;
}

double Holding(string s)
{
   double lots = 0;
   for(int i = PositionsTotal() - 1; i >= 0; i--)
      if(PositionSelectByTicket(PositionGetTicket(i)) && PositionGetString(POSITION_SYMBOL) == s && PositionGetInteger(POSITION_MAGIC) == Magic)
         lots += PositionGetDouble(POSITION_VOLUME) * (PositionGetInteger(POSITION_TYPE) == POSITION_TYPE_BUY ? 1 : -1);
   return lots;
}

// 平掉 want 方向以外的仓位，并把同方向的减到 want 手
bool Reduce(string s, double want, double step)
{
   double extra = MathAbs(Holding(s)) - MathAbs(want);
   bool all = true;
   trade.SetTypeFillingBySymbol(s);
   for(int i = PositionsTotal() - 1; i >= 0; i--)
   {
      ulong ticket = PositionGetTicket(i);
      if(!PositionSelectByTicket(ticket) || PositionGetString(POSITION_SYMBOL) != s || PositionGetInteger(POSITION_MAGIC) != Magic) continue;
      double lots = PositionGetDouble(POSITION_VOLUME), way = PositionGetInteger(POSITION_TYPE) == POSITION_TYPE_BUY ? 1 : -1;
      bool done = true;
      if(want * way <= 0) done = trade.PositionClose(ticket);
      else if(extra >= lots - step / 2) { done = trade.PositionClose(ticket); extra -= lots; }
      else if(extra > step / 2)
      {
         // 净额账户（美国平台）不支持部分平仓，要反向下单
         if(AccountInfoInteger(ACCOUNT_MARGIN_MODE) == ACCOUNT_MARGIN_MODE_RETAIL_HEDGING) done = trade.PositionClosePartial(ticket, extra);
         else done = way > 0 ? trade.Sell(extra, s) : trade.Buy(extra, s);
         extra = 0;
      }
      if(!done) { Print(s, " 平仓失败：", trade.ResultRetcodeDescription()); all = false; }
   }
   return all;
}

bool Adjust(int i, double equity) // 把净仓位调到慢线加快线。返回 false 下次再试
{
   string s = names[i];
   double want = Memory("s_" + s, 0) + Memory("f_" + s, 0), have = Holding(s);
   if(want == 0 && have == 0) return true;
   double ask = SymbolInfoDouble(s, SYMBOL_ASK), bid = SymbolInfoDouble(s, SYMBOL_BID), unit = Notional(s, bid);
   double step = SymbolInfoDouble(s, SYMBOL_VOLUME_STEP), least = SymbolInfoDouble(s, SYMBOL_VOLUME_MIN);
   if(unit <= 0 || step <= 0 || ask <= 0 || bid <= 0) { Print(s, " 没有报价，稍后再试"); return false; }
   double lots = MathMin(MathFloor(MathAbs(want) * equity / unit / step + 1e-9) * step, SymbolInfoDouble(s, SYMBOL_VOLUME_MAX));
   if(lots < least) lots = 0; // 本金太小，买不起最小手数
   double target = want > 0 ? lots : -lots;
   if(target * have > 0 && MathAbs(target - have) <= 0.1 * MathAbs(target)) return true;
   if(!Reduce(s, target, step)) return false;
   have = Holding(s);
   double add = NormalizeDouble(MathAbs(target) - MathAbs(have), 8);
   if(add < least) return true;
   if(vol[i] <= 0 && !DayVol(i)) return false;
   int digits = (int)SymbolInfoInteger(s, SYMBOL_DIGITS);
   double room = StopSigmas * vol[i];
   bool done = target > 0 ? trade.Buy(add, s, ask, NormalizeDouble(ask * (1 - room), digits), 0, "MultiStrategy")
                          : trade.Sell(add, s, bid, NormalizeDouble(bid * (1 + room), digits), 0, "MultiStrategy");
   if(!done) Print(s, " 下单失败：", trade.ResultRetcodeDescription());
   return done;
}
