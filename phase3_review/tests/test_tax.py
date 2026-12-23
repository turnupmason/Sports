"""第 11 项：NIIT 和联邦税率分开；收入线、取小、旧口径不变。python3 -m pytest tests/test_tax.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import tax_fix as F  # noqa
from tax_fix import Person, Rate, X  # noqa

G = {"短期": 10_000.0, "长期": 0.0, "合格分红": 100.0, "普通分红": 200.0, "免州税分红": 0.0, "利息": -50.0}
Z = [0.0, 0.0, 0.0]
t = lambda r, g=G: X.year_tax(g, Z, r)[0]


def test_fed_rate_never_switches_niit():
    for f in (.24, .32, .35, .37):
        a, b = t(Person(fed=f)), t(Person(fed=f, niit=True))
        assert abs(b - a - .038 * 10_300) < 1e-9


def test_threshold_by_status_and_lesser_of():
    base = t(Person())
    extra = lambda **k: round((t(Person(**k)) - base) / .038, 6)
    assert extra(status="单身", wage=150_000) == 0
    assert extra(status="单身", wage=195_000) == 5_300  # 只有超出 20 万的那部分
    assert extra(status="单身", wage=230_000) == 10_300
    assert extra(status="夫妻合报", wage=230_000) == 0
    assert extra(status="夫妻分报", wage=130_000) == 10_300


def test_loss_year_has_no_niit():
    g = dict(G, 短期=-20_000.0)
    assert t(Person(wage=300_000), g) == t(Person(), g)


def test_old_rate_untouched():
    assert abs(t(Rate(fed=.32)) - t(Rate(fed=.32, niit=False)) - .038 * 10_300) < 1e-9
    assert abs(t(Rate(fed=.24)) - t(Person(fed=.24))) < 1e-9
