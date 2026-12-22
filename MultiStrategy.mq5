// 两种模式，规则和 ea.py 一致：
// HoldOnly=true   只做多股指和黄金，按波动控制仓位（回测证据最好，默认）
// HoldOnly=false  三策略组合：外汇趋势、外汇利差、股指和黄金趋势（封存期没过关）
// 没有马丁、网格和亏损加仓。默认只在模拟账户运行。
#include <Trade/Trade.mqh>

input bool   HoldOnly    = true;
input string Symbols     = "US100,JP225,XAUUSD"; // 按平台的实际名称改。三策略组合再加 EURUSD,GBPUSD,AUDUSD,NZDUSD,USDJPY,USDCHF,USDCAD,USDNOK,USDSEK
input double TargetVol   = 0.10;   // 目标年波动
input double MaxGross    = 6.0;    // 总敞口上限，本金倍数
input double MaxDrawdown = 0.15;   // 从最高净值回撤到这里就全平并停机
input double StopSigmas  = 10.0;   // 每笔灾难止损，距离为日波动的倍数
input int    TradeHour   = 12;     // 平台时间几点以后调仓
input bool   AllowReal   = false;  // 模拟盘验证前不要打开
input long   Magic       = 20261222;

#define MAXS 20
#define BARS 253
CTrade trade;
string names[MAXS];
bool   isFx[MAXS];
double side[MAXS], carry[MAXS], vol[MAXS], goal[MAXS], ret[BARS][MAXS], decay[BARS];
int    count = 0;
string KEY;

int OnInit()
{
   if(!AllowReal && AccountInfoInteger(ACCOUNT_TRADE_MODE) == ACCOUNT_TRADE_MODE_REAL)
   {
      Print("真实账户，EA 不运行。先在模拟账户验证。");
      return INIT_FAILED;
   }
   string rest = Symbols + ",";
   count = 0;
   while(StringFind(rest, ",") >= 0)
   {
      int at = StringFind(rest, ",");
      string s = StringSubstr(rest, 0, at);
      rest = StringSubstr(rest, at + 1);
      if(s == "") continue;
      if(count >= MAXS || !SymbolSelect(s, true))
      {
         Print("品种不可用或太多：", s);
         return INIT_FAILED;
      }
      string base = SymbolInfoString(s, SYMBOL_CURRENCY_BASE), quote = SymbolInfoString(s, SYMBOL_CURRENCY_PROFIT);
      isFx[count] = base != quote && (base == "USD" || quote == "USD") && StringFind("USD EUR GBP AUD NZD JPY CHF CAD NOK SEK", base) >= 0;
      side[count] = isFx[count] && base == "USD" ? -1.0 : 1.0; // USDJPY 做多是看空外币
      names[count++] = s;
   }
   double sum = 0;
   for(int t = 0; t < BARS - 1; t++) { decay[t] = MathPow(0.5, (BARS - 2 - t) / 30.0); sum += decay[t]; }
   for(int t = 0; t < BARS - 1; t++) decay[t] /= sum;
   KEY = "MS" + IntegerToString(Magic) + "_";
   trade.SetExpertMagicNumber(Magic);
   EventSetTimer(60);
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
      for(int i = 0; i < count; i++) Reduce(names[i], 0, 0);
      return;
   }
   MqlDateTime now;
   TimeToStruct(TimeCurrent(), now);
   long today = (long)(TimeCurrent() / 86400);
   if(now.day_of_week == 0 || now.day_of_week == 6 || now.hour < TradeHour) return;
   if(today - (long)Memory("day", 0) < 7) return; // 每 7 个自然日（5 个交易日）调一次仓
   if(!Targets()) return;                         // 数据不全，下一分钟再试
   GlobalVariableSet(KEY + "day", (double)today);
   double band = 0;
   for(int i = 0; i < count; i++) band += 0.25 * MathAbs(goal[i]) / count;
   for(int i = 0; i < count; i++) Adjust(i, equity, band);
}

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

bool Targets()
{
   static double close[BARS], trend[MAXS], w[MAXS];
   int look[4] = {21, 63, 126, 252};
   int fx = 0;
   for(int i = 0; i < count; i++)
   {
      // shortcut: 各品种按根数对齐，假日不同会错开一两天，影响只在组合波动的估计上
      if(CopyClose(names[i], PERIOD_D1, 1, BARS, close) != BARS) { Print(names[i], " 日线不足"); return false; }
      double total = 0;
      for(int t = 0; t < BARS - 1; t++)
      {
         if(close[t] <= 0 || close[t + 1] <= 0) return false;
         ret[t][i] = MathLog(close[t + 1] / close[t]);
         total += decay[t] * ret[t][i] * ret[t][i];
      }
      vol[i] = MathSqrt(total);
      if(vol[i] <= 0) return false;
      trend[i] = 0;
      for(int k = 0; k < 4; k++) trend[i] += Clip(MathLog(close[BARS - 1] / close[BARS - 1 - look[k]]) / (vol[i] * MathSqrt(look[k]))) / 4;
      carry[i] = isFx[i] ? side[i] * YearlyCarry(names[i], close[BARS - 1]) : 0;
      if(isFx[i]) fx++;
      goal[i] = 0;
   }
   for(int s = 0; s < 3; s++) // 外汇趋势、外汇利差、其他品种趋势，各占一样的风险
   {
      for(int i = 0; i < count; i++)
      {
         double signal = 0;
         if(s == 0 && isFx[i] && !HoldOnly) signal = trend[i];
         if(s == 2 && !isFx[i]) signal = HoldOnly ? 1 : trend[i];
         if(s == 1 && isFx[i] && !HoldOnly)
         {
            double rank = 0.5;
            for(int j = 0; j < count; j++)
               if(isFx[j]) rank += carry[j] < carry[i] ? 1.0 : (carry[j] == carry[i] ? 0.5 : 0.0);
            signal = side[i] * ((rank - (fx + 1) / 2.0) / (fx / 2.0) + Clip(carry[i] * 50)) / 2;
         }
         w[i] = signal / vol[i];
      }
      double r = Risk(w);
      if(r > 0) for(int i = 0; i < count; i++) goal[i] += w[i] / r;
   }
   double risk = Risk(goal), gross = 0;
   if(risk <= 0) return false;
   for(int i = 0; i < count; i++) { goal[i] *= TargetVol / MathSqrt(252.0) / risk; gross += MathAbs(goal[i]); }
   if(gross > MaxGross) for(int i = 0; i < count; i++) goal[i] *= MaxGross / gross;
   return true;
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
void Reduce(string s, double want, double step)
{
   double extra = MathAbs(Holding(s)) - MathAbs(want);
   for(int i = PositionsTotal() - 1; i >= 0; i--)
   {
      ulong ticket = PositionGetTicket(i);
      if(!PositionSelectByTicket(ticket) || PositionGetString(POSITION_SYMBOL) != s || PositionGetInteger(POSITION_MAGIC) != Magic) continue;
      double lots = PositionGetDouble(POSITION_VOLUME), way = PositionGetInteger(POSITION_TYPE) == POSITION_TYPE_BUY ? 1 : -1;
      bool done = true;
      if(want * way <= 0) done = trade.PositionClose(ticket);
      else if(extra >= lots - step / 2) { done = trade.PositionClose(ticket); extra -= lots; }
      else if(extra > step / 2) { done = trade.PositionClosePartial(ticket, extra); extra = 0; }
      if(!done) Print(s, " 平仓失败：", trade.ResultRetcodeDescription());
   }
}

void Adjust(int i, double equity, double band)
{
   string s = names[i];
   double ask = SymbolInfoDouble(s, SYMBOL_ASK), bid = SymbolInfoDouble(s, SYMBOL_BID), unit = Notional(s, bid);
   double step = SymbolInfoDouble(s, SYMBOL_VOLUME_STEP), least = SymbolInfoDouble(s, SYMBOL_VOLUME_MIN);
   if(unit <= 0 || step <= 0 || ask <= 0 || bid <= 0) { Print(s, " 没有报价，跳过"); return; }
   double have = Holding(s);
   if(MathAbs(goal[i] - have * unit / equity) <= band) return;
   double lots = MathMin(MathFloor(MathAbs(goal[i]) * equity / unit / step + 1e-9) * step, SymbolInfoDouble(s, SYMBOL_VOLUME_MAX));
   if(lots < least) lots = 0; // 本金太小，买不起最小手数
   double want = goal[i] > 0 ? lots : -lots;
   Reduce(s, want, step);
   have = Holding(s);
   double add = NormalizeDouble(MathAbs(want) - MathAbs(have), 8);
   if(add < least || want * have < 0) return;
   int digits = (int)SymbolInfoInteger(s, SYMBOL_DIGITS);
   double room = StopSigmas * vol[i];
   bool done = want > 0 ? trade.Buy(add, s, ask, NormalizeDouble(ask * (1 - room), digits), 0, "MultiStrategy")
                        : trade.Sell(add, s, bid, NormalizeDouble(bid * (1 + room), digits), 0, "MultiStrategy");
   if(!done) Print(s, " 下单失败：", trade.ResultRetcodeDescription());
}
