import unittest

import numpy as np
import pandas as pd

import factors
import lineups
import nba


@unittest.skipUnless(nba.REPO.exists(), "先运行 python nba.py update")
class NoPeeking(unittest.TestCase):
    def test_changing_results_never_changes_same_day_features(self):
        """把某天及以后的比分、球员和球队数据全部打乱，那天的特征必须一个数都不变。"""
        games, box, team = nba.load()
        games = games[games.season == 2024]
        box, team = box[box.game_id.isin(games.game_id)], team[team.game_id.isin(games.game_id)]
        day = games.game_date[games.game_date >= "2024-01-15"].iloc[0]
        games = games[games.game_date <= day]
        crew = pd.DataFrame({"game_id": games.game_id, "official_display_name": "裁判"})

        def table(g, b, t):
            return nba.build(g, b, t, extra=factors.Factors(g, {}, crew))[0]
        before = table(games, box, team)

        rng = np.random.default_rng(0)
        g2, b2, t2 = games.copy(), box.copy(), team.copy()
        late = set(games.game_id[games.game_date == day])
        q = g2.game_id.isin(late)
        g2.loc[q, ["home_score", "away_score"]] = rng.integers(60, 200, (q.sum(), 2))
        q = b2.game_id.isin(late)
        b2.loc[q, ["minutes"] + nba.STATS] = rng.uniform(1, 60, (q.sum(), 1 + nba.NS))
        q = t2.game_id.isin(late)
        t2 = t2.astype({c: float for c in t2.columns[2:]})
        t2.loc[q, t2.columns[2:]] = rng.integers(20, 120, (q.sum(), len(t2.columns) - 2))
        after = table(g2, b2, t2)

        cols = [c for c in before if c not in ("home_score", "away_score", "date")]
        self.assertGreater((before.date == day).sum(), 3)
        np.testing.assert_array_equal(before[cols].to_numpy(float), after[cols].to_numpy(float))
        self.assertFalse((before.home_score == after.home_score).all())


class Names(unittest.TestCase):
    def test_player_names_match_across_sources(self):
        self.assertEqual(lineups.plain("Luka Dončić"), lineups.plain("Luka Doncic"))
        self.assertEqual(lineups.plain("Morez Johnson Jr."), lineups.plain("Morez Johnson"))
        self.assertEqual(lineups.plain("De'Anthony Melton"), lineups.plain("DeAnthony Melton"))


if __name__ == "__main__":
    unittest.main()
