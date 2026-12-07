# -*- coding: utf-8 -*-
"""
实验二  A*算法
包含两个问题：
    问题1：10×10 网格最短路径（A* / 贪婪搜索）
    问题2：八数码问题（A* / 贪婪搜索）
评价函数：
    A*      : F(n) = G(n) + H(n)
    贪婪搜索: F(n) = H(n)
"""

import itertools
from heapq import heappop, heappush

# ============================================================
# 问题1：10×10 网格最短路径
# ============================================================
GRID_SIZE = 10
START = (4, 2)          # 起点 (x, y)
GOAL = (4, 8)           # 终点 (x, y)

# 根据课件示例还原的障碍地形：中间一堵墙，需要从右侧绕行
OBSTACLES = {
    (4, 4), (4, 5), (4, 6),      # 正前方墙体
    (3, 4), (3, 5), (3, 6),      # 左侧绕行墙体
    (5, 3), (5, 5), (6, 6),      # 排除更短的斜向绕行
}

# 八方向移动：横/纵代价 10，对角代价 14
MOVES = [
    (0, 1, 10), (1, 0, 10), (0, -1, 10), (-1, 0, 10),
    (1, 1, 14), (1, -1, 14), (-1, 1, 14), (-1, -1, 14),
]


def grid_h(pos):
    """启发函数：曼哈顿距离 × 10。"""
    return (abs(pos[0] - GOAL[0]) + abs(pos[1] - GOAL[1])) * 10


def in_grid(pos):
    x, y = pos
    return 0 <= x < GRID_SIZE and 0 <= y < GRID_SIZE and pos not in OBSTACLES


def rebuild_grid_path(came_from, end):
    path = []
    cur = end
    while cur is not None:
        path.append(cur)
        cur = came_from[cur]
    return path[::-1]


def search_grid(mode="astar"):
    """在网格上搜索路径。mode: 'astar' 或 'greedy'。"""
    counter = itertools.count()
    g_score = {START: 0}
    came_from = {START: None}
    closed = set()
    h0 = grid_h(START)
    heap = [(h0, h0, next(counter), START)]   # (F, H, 序号, 位置)

    while heap:
        f, h, _, cur = heappop(heap)
        if cur in closed:
            continue
        if cur == GOAL:
            path = rebuild_grid_path(came_from, cur)
            cost = g_score[cur]
            return path, cost, len(path) - 1

        closed.add(cur)
        for dx, dy, move_cost in MOVES:
            nxt = (cur[0] + dx, cur[1] + dy)
            if not in_grid(nxt):
                continue
            new_g = g_score[cur] + move_cost
            if new_g < g_score.get(nxt, float("inf")):
                g_score[nxt] = new_g
                came_from[nxt] = cur
                new_h = grid_h(nxt)
                new_f = new_h if mode == "greedy" else new_g + new_h
                if nxt in closed:           # 允许更优路径重新扩展
                    closed.remove(nxt)
                heappush(heap, (new_f, new_h, next(counter), nxt))

    return None, None, 0


def print_grid(path):
    """用字符画输出 10×10 网格：S 起点、G 终点、# 障碍、* 路径。"""
    marks = {START: "S", GOAL: "G"}
    if path:
        for p in path[1:-1]:
            marks[p] = "*"
    print("      " + " ".join(f"{i:>2}" for i in range(GRID_SIZE)))
    for y in range(GRID_SIZE):
        row = []
        for x in range(GRID_SIZE):
            p = (x, y)
            if p in marks:
                row.append(marks[p])
            elif p in OBSTACLES:
                row.append("#")
            else:
                row.append(".")
        print(f"y={y:<2}  " + "  ".join(row))


# ============================================================
# 问题2：八数码问题
# ============================================================
GOAL_PUZZLE = (1, 2, 3, 8, 0, 4, 7, 6, 5)
SAMPLE_1 = (2, 8, 3, 1, 6, 4, 7, 0, 5)
SAMPLE_2 = (8, 2, 3, 1, 6, 4, 7, 0, 5)
GOAL_POS = {v: i for i, v in enumerate(GOAL_PUZZLE)}

# 空格移动方向：上、左、下、右（与课件给出的 5 步解一致）
PUZZLE_MOVES = [(-1, 0, "上"), (0, -1, "左"), (1, 0, "下"), (0, 1, "右")]


def inversion_count(state):
    nums = [v for v in state if v != 0]
    return sum(1 for i in range(len(nums)) for j in range(i + 1, len(nums)) if nums[i] > nums[j])


def is_solvable(state):
    """3×3 八数码：初始与目标状态逆序数奇偶性相同才有解。"""
    return inversion_count(state) % 2 == inversion_count(GOAL_PUZZLE) % 2


def puzzle_h(state):
    """启发函数：各数字棋子到目标位置曼哈顿距离之和。"""
    total = 0
    for i, v in enumerate(state):
        if v == 0:
            continue
        goal_i = GOAL_POS[v]
        total += abs(i // 3 - goal_i // 3) + abs(i % 3 - goal_i % 3)
    return total


def rebuild_puzzle_path(came_from, end):
    path = []
    cur = end
    while cur is not None:
        path.append(cur)
        cur = came_from[cur]
    return path[::-1]


def search_puzzle(start, mode="astar"):
    """八数码搜索。返回 (状态路径, 移动序列) 或 (None, None)。"""
    if not is_solvable(start):
        return None, None

    counter = itertools.count()
    g_score = {start: 0}
    came_from = {start: None}
    move_of = {start: ""}
    closed = set()
    h0 = puzzle_h(start)
    heap = [(h0, h0, next(counter), start)]

    while heap:
        f, h, _, cur = heappop(heap)
        if cur in closed:
            continue
        if cur == GOAL_PUZZLE:
            return rebuild_puzzle_path(came_from, cur), \
                   [move_of[s] for s in rebuild_puzzle_path(came_from, cur)[1:]]

        closed.add(cur)
        zero = cur.index(0)
        r, c = divmod(zero, 3)
        for dr, dc, label in PUZZLE_MOVES:
            nr, nc = r + dr, c + dc
            if not (0 <= nr < 3 and 0 <= nc < 3):
                continue
            nz = nr * 3 + nc
            nxt = list(cur)
            nxt[zero], nxt[nz] = nxt[nz], nxt[zero]
            nxt = tuple(nxt)
            new_g = g_score[cur] + 1
            if new_g < g_score.get(nxt, float("inf")):
                g_score[nxt] = new_g
                came_from[nxt] = cur
                move_of[nxt] = label
                new_h = puzzle_h(nxt)
                new_f = new_h if mode == "greedy" else new_g + new_h
                if nxt in closed:
                    closed.remove(nxt)
                heappush(heap, (new_f, new_h, next(counter), nxt))

    return None, None


def fmt_puzzle(state):
    return "/".join("".join(str(v) if v != 0 else "0" for v in state[i:i + 3]) for i in (0, 3, 6))


# ============================================================
# 主程序
# ============================================================
def main():
    print("=" * 60)
    print("实验二  A*算法 —— 运行结果")
    print("=" * 60)

    print("\n【问题1】10×10 网格最短路径")
    print(f"起点：{START}   终点：{GOAL}   障碍数：{len(OBSTACLES)}")
    for mode, name in (("astar", "A*算法"), ("greedy", "贪婪搜索")):
        path, cost, steps = search_grid(mode)
        print(f"\n-- {name} --")
        print("路径：" + "→".join(str(p) for p in path))
        print(f"总步数：{steps}    总代价 G：{cost}")
        print_grid(path)

    print("\n" + "=" * 60)
    print("【问题2】八数码问题")
    print(f"目标状态：{fmt_puzzle(GOAL_PUZZLE)}")
    for idx, start in enumerate((SAMPLE_1, SAMPLE_2), 1):
        print(f"\n测试样例{idx}：{fmt_puzzle(start)}"
              f"（逆序数={inversion_count(start)}，"
              f"{'有解' if is_solvable(start) else '无解'}）")
        for mode, name in (("astar", "A*算法"), ("greedy", "贪婪搜索")):
            path, moves = search_puzzle(start, mode)
            if path is None:
                print(f"  {name}：该目标状态不可达！")
            else:
                print(f"  {name}：总步数 {len(path) - 1}，"
                      f"空格移动序列：{''.join(moves)}")
                for i, s in enumerate(path):
                    print(f"    第{i}步：{fmt_puzzle(s)}")

    print("\n" + "=" * 60)
    print("运行结束。")


if __name__ == "__main__":
    main()
