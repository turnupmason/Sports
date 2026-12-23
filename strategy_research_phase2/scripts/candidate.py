"""账户 C 用的候选：按 configs/acceptance.json 事先写好的规则选出（唯一“可靠改进”是 A2）。
一句话：六份里至少三份同时改主意才下单；其余和修正版 B+ 完全一样。新增 1 个参数。"""


def candidate(desk=None):
    return {"thr": .4}
