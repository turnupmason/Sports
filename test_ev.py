import unittest

import ev

NBA = "basketball_nba"


def game(sharp, soft, book="draftkings", market="h2h", updated="2027-01-10T20:00:00Z"):
    def quote(key, prices, at):
        return {"key": key, "markets": [{"key": market, "last_update": at, "outcomes": [
            {"name": n, "price": p, **({} if pt is None else {"point": pt})} for n, p, pt in prices]}]}
    return {"id": "g1", "commence_time": "2027-01-11T00:00:00Z", "home_team": "H", "away_team": "A",
            "bookmakers": [quote("pinnacle", sharp, "2027-01-10T20:00:00Z"), quote(book, soft, updated)]}


def shot(at, g):
    return {"taken_at": at, "games": [g]}


EVEN = [("H", 1.95, None), ("A", 1.95, None)]
GOOD = [("H", 2.10, None), ("A", 1.75, None)]
EARLY, LATE = "2027-01-10T20:01:00+00:00", "2027-01-10T23:00:00+00:00"


class Test(unittest.TestCase):
    def test_devig(self):
        self.assertAlmostEqual(sum(ev.devig([1.25, 4.2])), 1)
        self.assertAlmostEqual(ev.devig([1.91, 1.91])[0], 0.5)
        self.assertLess(ev.devig([1.25, 4.2])[1], (1 / 4.2) / (1 / 1.25 + 1 / 4.2))

    def test_finds_positive_ev(self):
        bet, = ev.find_bets(shot(EARLY, game(EVEN, GOOD))).values()
        self.assertEqual(bet["name"], "H")
        self.assertAlmostEqual(bet["ev"], 0.05)

    def test_fee_removes_edge(self):
        thin = [("H", 2.06, None), ("A", 1.80, None)]
        self.assertTrue(ev.find_bets(shot(EARLY, game(EVEN, thin))))
        self.assertFalse(ev.find_bets(shot(EARLY, game(EVEN, thin, book="kalshi"))))

    def test_skips_live_stale_absurd_and_other_points(self):
        self.assertFalse(ev.find_bets(shot("2027-01-11T00:30:00+00:00", game(EVEN, GOOD))))
        self.assertFalse(ev.find_bets(shot(EARLY, game(EVEN, GOOD, updated="2027-01-10T18:00:00Z"))))
        self.assertFalse(ev.find_bets(shot(EARLY, game(EVEN, [("H", 3.0, None), ("A", 1.4, None)]))))
        a = [("H", 1.95, -3.5), ("A", 1.95, 3.5)]
        b = [("H", 2.10, -4.5), ("A", 1.75, 4.5)]
        self.assertFalse(ev.find_bets(shot(EARLY, game(a, b, market="spreads"))))

    def clv(self, market, sharp, soft, close, sport=NBA):
        bet, = ev.replay(sport, [shot(EARLY, game(sharp, soft, market=market)),
                                 shot(LATE, game(close, close, market=market))])
        return bet["clv"]

    def test_clv_sign_when_line_moves(self):
        sharp = [("H", 1.95, -3.5), ("A", 1.95, 3.5)]
        soft = [("H", 2.10, -3.5), ("A", 1.75, 3.5)]
        toward = [("H", 1.95, -5.5), ("A", 1.95, 5.5)]
        away = [("H", 1.95, -1.5), ("A", 1.95, 1.5)]
        self.assertGreater(self.clv("spreads", sharp, soft, toward), 0.05)
        self.assertLess(self.clv("spreads", sharp, soft, away), 0.05)
        over = [("Over", 1.95, 220.5), ("Under", 1.95, 220.5)]
        soft = [("Over", 2.10, 220.5), ("Under", 1.75, 220.5)]
        up = [("Over", 1.95, 224.5), ("Under", 1.95, 224.5)]
        self.assertGreater(self.clv("totals", over, soft, up), 0.05)

    def test_clv_missing_without_later_close(self):
        bet, = ev.replay(NBA, [shot(LATE, game(EVEN, GOOD))])
        self.assertIsNone(bet["clv"])


if __name__ == "__main__":
    unittest.main()
