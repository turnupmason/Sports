// 假的 MT5：把 MultiStrategy.mq5 原样编译进来，读 test_ea.py 写的行情，核对仓位和风控。
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <iostream>
#include <fstream>
#include <map>
#include <string>
#include <vector>
using std::string; typedef unsigned long ulong;
#define input static
enum { INIT_FAILED, INIT_SUCCEEDED, ACCOUNT_TRADE_MODE, ACCOUNT_TRADE_MODE_DEMO, ACCOUNT_TRADE_MODE_REAL, ACCOUNT_EQUITY, SYMBOL_CURRENCY_BASE, SYMBOL_CURRENCY_PROFIT,
  SYMBOL_SWAP_LONG, SYMBOL_SWAP_SHORT, SYMBOL_SWAP_MODE, SYMBOL_SWAP_MODE_POINTS, SYMBOL_SWAP_MODE_INTEREST_CURRENT, SYMBOL_SWAP_MODE_INTEREST_OPEN, SYMBOL_SWAP_MODE_CURRENCY_DEPOSIT,
  SYMBOL_POINT, SYMBOL_TRADE_TICK_SIZE, SYMBOL_TRADE_TICK_VALUE, SYMBOL_ASK, SYMBOL_BID, SYMBOL_VOLUME_STEP, SYMBOL_VOLUME_MIN, SYMBOL_VOLUME_MAX, SYMBOL_DIGITS, PERIOD_D1,
  POSITION_SYMBOL, POSITION_MAGIC, POSITION_VOLUME, POSITION_TYPE, POSITION_TYPE_BUY, POSITION_TYPE_SELL };
struct Sym { string base, quote; double carry; std::vector<double> close; };
struct Pos { ulong id; string s; double lots; bool buy; double sl; };
std::map<string, Sym> book; std::vector<Pos> pos; std::map<string, double> globals;
double equity = 1e6; int mode = ACCOUNT_TRADE_MODE_DEMO, orders = 0; long clock_ = 20440L * 86400 + 13 * 3600; ulong next_ = 1; Pos* cur;
struct MqlDateTime { int day_of_week, hour; };
long TimeCurrent() { return clock_; }
void TimeToStruct(long t, MqlDateTime& d) { d.day_of_week = (t / 86400 + 4) % 7; d.hour = t % 86400 / 3600; }
template <class... A> void Print(A... a) { ((std::cerr << a), ...); std::cerr << "\n"; }
template <class... A> void Alert(A... a) { Print(a...); }
#define MathPow pow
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
long AccountInfoInteger(int) { return mode; } double AccountInfoDouble(int) { return equity; }
bool GlobalVariableCheck(string k) { return globals.count(k); } double GlobalVariableGet(string k) { return globals[k]; } void GlobalVariableSet(string k, double v) { globals[k] = v; }
string SymbolInfoString(string s, int k) { return k == SYMBOL_CURRENCY_BASE ? book[s].base : book[s].quote; }
long SymbolInfoInteger(string s, int k) { return k == SYMBOL_DIGITS ? 5 : SYMBOL_SWAP_MODE_INTEREST_CURRENT; }
double SymbolInfoDouble(string s, int k) {
  double p = book[s].close.back();
  switch (k) { case SYMBOL_SWAP_LONG: return 100 * book[s].carry - 1; case SYMBOL_SWAP_SHORT: return -100 * book[s].carry - 1;
    case SYMBOL_TRADE_TICK_SIZE: return 1e-5; case SYMBOL_TRADE_TICK_VALUE: return 1000 / p * 1e-5; // 1 手名义 1000 美元
    case SYMBOL_ASK: case SYMBOL_BID: return p; case SYMBOL_VOLUME_STEP: case SYMBOL_VOLUME_MIN: return 0.01; case SYMBOL_VOLUME_MAX: return 1e9; }
  return 0; }
int CopyClose(string s, int, int, int n, double* out) { auto& c = book[s].close; if ((int)c.size() < n) return -1; std::copy(c.end() - n, c.end(), out); return n; }
int PositionsTotal() { return pos.size(); } ulong PositionGetTicket(int i) { return pos[i].id; }
bool PositionSelectByTicket(ulong t) { for (auto& p : pos) if (p.id == t) { cur = &p; return true; } return false; }
string PositionGetString(int) { return cur->s; } double PositionGetDouble(int) { return cur->lots; }
extern const long MAGIC; long PositionGetInteger(int k) { return k == POSITION_MAGIC ? MAGIC : cur->buy ? POSITION_TYPE_BUY : POSITION_TYPE_SELL; }
struct CTrade { void SetExpertMagicNumber(long) {} string ResultRetcodeDescription() { return "?"; }
  bool open(double l, string s, double sl, bool b) { orders++; pos.push_back({next_++, s, l, b, sl}); return true; }
  bool Buy(double l, string s, double, double sl, double, string) { return open(l, s, sl, true); } bool Sell(double l, string s, double, double sl, double, string) { return open(l, s, sl, false); }
  bool PositionClose(ulong t) { orders++; for (size_t i = 0; i < pos.size(); i++) if (pos[i].id == t) { pos.erase(pos.begin() + i); return true; } return false; }
  bool PositionClosePartial(ulong t, double l) { orders++; PositionSelectByTicket(t); cur->lots -= l; return true; } };
double Holding(string); void Reduce(string, double, double); bool Targets(); void Adjust(int, double, double); double Notional(string, double);
#include "ea_under_test.h"
const long MAGIC = Magic;
#define CHECK(x) if (!(x)) { printf("失败：%s\n", #x); return 1; }
int main(int, char** argv) {
  std::ifstream f(argv[1]); string s;
  while (f >> s) { Sym y; int n; f >> y.base >> y.quote >> y.carry >> n; y.close.resize(n); for (auto& c : y.close) f >> c; book[s] = y; }
  mode = ACCOUNT_TRADE_MODE_REAL; CHECK(OnInit() == INIT_FAILED);
  mode = ACCOUNT_TRADE_MODE_DEMO; CHECK(OnInit() == INIT_SUCCEEDED);
  while ((clock_ / 86400 + 4) % 7 != 2) clock_ += 86400;
  OnTimer(); CHECK(!pos.empty());
  for (int i = 0; i < count; i++) printf("%s %.10f %.10f\n", names[i].c_str(), goal[i], Holding(names[i]) * 1000 / equity);
  for (auto& p : pos) CHECK(p.buy ? p.sl < book[p.s].close.back() : p.sl > book[p.s].close.back());
  int before = orders; clock_ += 60; OnTimer(); CHECK(orders == before);            // 同一周不重复下单
  clock_ += 7 * 86400; OnTimer(); CHECK(orders == before);                          // 目标没变就不动
  for (auto& x : book) { auto& c = x.second.close; double b = c[0]; for (auto& v : c) v = b * b / v; x.second.carry *= -1; } // 行情全部反过来
  clock_ += 7 * 86400; OnTimer();
  for (int i = 0; i < count; i++) { double h = Holding(names[i]) * 1000 / equity; CHECK(h * goal[i] >= 0); CHECK(fabs(h - goal[i]) < 0.1); int n = 0; for (auto& p : pos) n += p.s == names[i]; CHECK(n <= 1); }
  equity = 3e5 * 2; clock_ += 60; OnTimer(); CHECK(pos.empty());                    // 回撤 40%，全平
  equity = 1e6; clock_ += 7 * 86400; OnTimer(); CHECK(pos.empty());                 // 停机后不会自己重启
  puts("ok");
}
