// 假的 MT5：把 MultiStrategy.mq5 原样编译进来，读 test_ea.py 写的行情，核对仓位和风控。
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <iostream>
#include <fstream>
#include <map>
#include <string>
#include <vector>
using std::string; typedef unsigned long ulong; typedef long datetime; typedef unsigned char uchar; typedef unsigned short ushort;
#define input static
enum { INIT_FAILED, INIT_SUCCEEDED, ACCOUNT_TRADE_MODE, ACCOUNT_TRADE_MODE_DEMO, ACCOUNT_TRADE_MODE_REAL, ACCOUNT_EQUITY, ACCOUNT_MARGIN_MODE, ACCOUNT_MARGIN_MODE_RETAIL_HEDGING, ACCOUNT_MARGIN_MODE_RETAIL_NETTING, SYMBOL_CURRENCY_BASE, SYMBOL_CURRENCY_PROFIT,
  SYMBOL_SWAP_LONG, SYMBOL_SWAP_SHORT, SYMBOL_SWAP_MODE, SYMBOL_SWAP_MODE_POINTS, SYMBOL_SWAP_MODE_INTEREST_CURRENT, SYMBOL_SWAP_MODE_INTEREST_OPEN, SYMBOL_SWAP_MODE_CURRENCY_DEPOSIT,
  SYMBOL_POINT, SYMBOL_TRADE_TICK_SIZE, SYMBOL_TRADE_TICK_VALUE, SYMBOL_ASK, SYMBOL_BID, SYMBOL_VOLUME_STEP, SYMBOL_VOLUME_MIN, SYMBOL_VOLUME_MAX, SYMBOL_DIGITS, PERIOD_D1, PERIOD_M5, MQL_TESTER,
  POSITION_SYMBOL, POSITION_MAGIC, POSITION_VOLUME, POSITION_TYPE, POSITION_TYPE_BUY, POSITION_TYPE_SELL };
struct MqlRates { long time; double open, high, low, close; long spread; };
struct Sym { string base, quote; double carry; std::vector<double> close; std::vector<MqlRates> m5; };
struct Pos { ulong id; string s; double lots; bool buy; double sl; };
std::map<string, Sym> book; std::vector<Pos> pos; std::map<string, double> globals;
double equity = 1e6; int mode = ACCOUNT_TRADE_MODE_DEMO, orders = 0; long clock_ = 20440L * 86400 + 13 * 3600; ulong next_ = 1; Pos* cur;
struct MqlDateTime { int year, mon, day, hour, min, sec, day_of_week, day_of_year; };
long TimeCurrent() { return clock_; } long TimeTradeServer() { return clock_; } long TimeGMT() { return clock_ - 3 * 3600; } // 平台比格林尼治快 3 小时
void TimeToStruct(long t, MqlDateTime& d) { tm x; gmtime_r(&t, &x); d = {x.tm_year + 1900, x.tm_mon + 1, x.tm_mday, x.tm_hour, x.tm_min, x.tm_sec, x.tm_wday, x.tm_yday}; }
long StructToTime(MqlDateTime d) { tm x = {}; x.tm_year = d.year - 1900; x.tm_mon = d.mon - 1; x.tm_mday = d.day; return timegm(&x); }
#define ZeroMemory(x) memset(&x, 0, sizeof x)
#define EMPTY_VALUE 1.7976931348623157e308
#define MathRound round
bool MQLInfoInteger(int) { return false; }
template <class... A> void Print(A... a) { ((std::cerr << a), ...); std::cerr << "\n"; }
template <class... A> void Alert(A... a) { Print(a...); }
#define MathPow pow
#define MathSin sin
#define MathCos cos
#define MathSqrt(x) sqrt((double)(x))
#define MathLog log
#define MathAbs(x) fabs((double)(x))
#define MathFloor floor
double MathMax(double a, double b) { return std::max(a, b); } double MathMin(double a, double b) { return std::min(a, b); }
double NormalizeDouble(double x, int d) { double k = pow(10, d); return round(x * k) / k; }
int StringFind(string a, string b) { auto i = a.find(b); return i == string::npos ? -1 : (int)i; }
string StringSubstr(string a, int i, int n = -1) { return a.substr(i, n < 0 ? string::npos : n); }
string IntegerToString(long x) { return std::to_string(x); }
bool SymbolSelect(string s, bool) { return book.count(s); }
void EventSetTimer(int) {} void EventKillTimer() {}
const bool netting = getenv("NETTING"); long AccountInfoInteger(int k) { return k == ACCOUNT_TRADE_MODE ? mode : netting ? ACCOUNT_MARGIN_MODE_RETAIL_NETTING : ACCOUNT_MARGIN_MODE_RETAIL_HEDGING; } double AccountInfoDouble(int) { return equity; }
bool GlobalVariableCheck(string k) { return globals.count(k); } double GlobalVariableGet(string k) { return globals[k]; } void GlobalVariableSet(string k, double v) { globals[k] = v; }
string SymbolInfoString(string s, int k) { return k == SYMBOL_CURRENCY_BASE ? book[s].base : book[s].quote; }
long SymbolInfoInteger(string s, int k) { return k == SYMBOL_DIGITS ? 5 : SYMBOL_SWAP_MODE_INTEREST_CURRENT; }
double SymbolInfoDouble(string s, int k) {
  Sym& y = book[s]; double p = y.m5.empty() ? y.close.back() : y.m5.back().close;
  switch (k) { case SYMBOL_SWAP_LONG: return 100 * book[s].carry - 1; case SYMBOL_SWAP_SHORT: return -100 * book[s].carry - 1;
    case SYMBOL_TRADE_TICK_SIZE: return 1e-5; case SYMBOL_TRADE_TICK_VALUE: return 1000 / p * 1e-5; // 1 手名义 1000 美元
    case SYMBOL_POINT: return y.quote == "JPY" ? 1e-3 : 1e-5;
    case SYMBOL_BID: return p; case SYMBOL_ASK: return p + (y.m5.empty() ? 0 : y.m5.back().spread * SymbolInfoDouble(s, SYMBOL_POINT)); case SYMBOL_VOLUME_STEP: case SYMBOL_VOLUME_MIN: return 0.01; case SYMBOL_VOLUME_MAX: return 1e9; }
  return 0; }
int CopyClose(string s, int, int, int n, double* out) { auto& c = book[s].close; if ((int)c.size() < n) return -1; std::copy(c.end() - n, c.end(), out); return n; }
int CopyRates(string s, int, int, int n, MqlRates* out) { auto& c = book[s].m5; n = std::min(n, (int)c.size()); std::copy(c.end() - n, c.end(), out); return n; }
int PositionsTotal() { return pos.size(); } ulong PositionGetTicket(int i) { return pos[i].id; }
bool PositionSelectByTicket(ulong t) { for (auto& p : pos) if (p.id == t) { cur = &p; return true; } return false; }
string PositionGetString(int) { return cur->s; } double PositionGetDouble(int) { return cur->lots; }
extern const long MAGIC; long PositionGetInteger(int k) { return k == POSITION_MAGIC ? MAGIC : cur->buy ? POSITION_TYPE_BUY : POSITION_TYPE_SELL; }
struct CTrade { void SetExpertMagicNumber(long) {} void SetTypeFillingBySymbol(string) {} string ResultRetcodeDescription() { return "?"; }
  bool open(double l, string s, double sl, bool b) { orders++; if (netting) for (size_t i = 0; i < pos.size(); i++) if (pos[i].s == s) { double net = (pos[i].buy ? 1 : -1) * pos[i].lots + (b ? l : -l); if (fabs(net) < 1e-9) pos.erase(pos.begin() + i); else { pos[i].lots = fabs(net); pos[i].buy = net > 0; } return true; }
    pos.push_back({next_++, s, l, b, sl}); return true; }
  bool Buy(double l, string s, double = 0, double sl = 0, double = 0, string = "") { return open(l, s, sl, true); } bool Sell(double l, string s, double = 0, double sl = 0, double = 0, string = "") { return open(l, s, sl, false); }
  bool PositionClose(ulong t) { orders++; for (size_t i = 0; i < pos.size(); i++) if (pos[i].id == t) { pos.erase(pos.begin() + i); return true; } return false; }
  bool PositionClosePartial(ulong t, double l) { if (netting) return false; orders++; PositionSelectByTicket(t); cur->lots -= l; return true; } };
double Holding(string); bool Reduce(string, double, double); bool Targets(); bool Adjust(int, double); bool DayVol(int); void Quick(); double YearlyCarry(string, double); double Notional(string, double);
#include "ea_under_test.h"
const long MAGIC = Magic;
#define CHECK(x) if (!(x)) { printf("失败：%s\n", #x); return 1; }
int main(int argc, char** argv) {
  std::ifstream f(argv[1]); string s;
  while (f >> s) { Sym y; int n; f >> y.base >> y.quote >> y.carry >> n; y.close.resize(n); for (auto& c : y.close) f >> c; book[s] = y; }
  if (argc > 2) { // 快线：读 5 分钟线，打印特征和预测
    FILE* q = fopen(argv[2], "rb"); long n; char name[8] = {};
    while (fread(name, 1, 6, q) == 6) { CHECK(fread(&n, 8, 1, q) == 1); auto& b = book[name].m5; b.resize(n); CHECK((long)fread(b.data(), sizeof(MqlRates), n, q) == n); clock_ = std::max(clock_ * 0 + b.back().time, clock_ == 20440L * 86400 + 13 * 3600 ? 0 : clock_); }
    clock_ += 300 + 7; CHECK(OnInit() == INIT_SUCCEEDED);
    globals[KEY + "day"] = clock_ / 86400; equity = 1e7; // 只看快线
    OnTimer();
    for (int j = 0; j < FAST; j++) { bool ok = Features(j, ToUtc(lastBar)); printf("%s %d %.12g %.12g %.10g %.10g", FASTPAIRS[j].c_str(), ok, fastVol[j], ok ? Predict() : 0, Memory("f_" + FASTPAIRS[j], 0), Holding(FASTPAIRS[j]) * 1000 / equity); for (float v : x_) printf(" %.9g", v); puts(""); }
    int before = orders; clock_ += 10; OnTimer(); CHECK(orders == before);
    puts("ok"); return 0;
  }
  mode = ACCOUNT_TRADE_MODE_REAL; CHECK(OnInit() == INIT_FAILED);
  mode = ACCOUNT_TRADE_MODE_DEMO; CHECK(OnInit() == INIT_SUCCEEDED);
  while ((clock_ / 86400 + 4) % 7 != 2) clock_ += 86400;
  OnTimer(); CHECK(!pos.empty());
  for (int i = 0; i < count; i++) if (isSlow[i]) printf("%s %.10f %.10f\n", names[i].c_str(), goal[i], Holding(names[i]) * 1000 / equity);
  for (auto& p : pos) CHECK(p.buy ? p.sl < book[p.s].close.back() : p.sl > book[p.s].close.back());
  int before = orders; clock_ += 60; OnTimer(); CHECK(orders == before);            // 同一周不重复下单
  clock_ += 7 * 86400; OnTimer(); CHECK(orders == before);                          // 目标没变就不动
  for (auto& x : book) { auto& c = x.second.close; double b = c[0]; for (auto& v : c) v = b * b / v; x.second.carry *= -1; } // 行情全部反过来
  clock_ += 7 * 86400; OnTimer();
  for (int i = 0; i < count; i++) { double h = Holding(names[i]) * 1000 / equity; CHECK(h * goal[i] >= 0); CHECK(fabs(h - goal[i]) < 0.1); if (!isSlow[i]) continue; int n = 0; for (auto& p : pos) n += p.s == names[i]; CHECK(n <= 1); }
  int partial = -1;
  for (int i = 0; i < count && partial < 0; i++) if (isSlow[i] && fabs(Holding(names[i])) > 1) partial = i;
  CHECK(partial >= 0); globals[KEY + "s_" + names[partial]] /= 2; stale[partial] = true; // 减半
  double was = Holding(names[partial]); clock_ += 60; OnTimer(); CHECK(fabs(Holding(names[partial]) / was - 0.5) < 0.02 && !stale[partial]);
  equity = 3e5 * 2; clock_ += 60; OnTimer(); CHECK(pos.empty());                    // 回撤 40%，全平
  equity = 1e6; clock_ += 7 * 86400; OnTimer(); CHECK(pos.empty());                 // 停机后不会自己重启
  puts("ok");
}
