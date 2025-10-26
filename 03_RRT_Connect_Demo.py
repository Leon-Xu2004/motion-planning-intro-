import numpy as np
import random
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter


class Node:
    """RRT 节点类"""
    def __init__(self, pos, parent=-1):
        self.pos = np.asarray(pos, dtype=float)
        self.parent = parent


class RRT_Connect:
    """RRT-Connect 双树路径规划"""
    def __init__(self, start, goal,
                 step_size=0.4, goal_radius=0.05, goal_bias=0.1, max_iters=1000,
                 x_range=(0.0, 10.0), y_range=(0.0, 10.0),
                 obstacles=None):
        self.start = Node(start)
        self.goal = Node(goal)
        self.step_size = step_size
        self.goal_bias = goal_bias
        self.goal_radius = goal_radius
        self.max_iters = max_iters
        self.x_min, self.x_max = x_range
        self.y_min, self.y_max = y_range
        self.tree_a = [self.start]
        self.tree_b = [self.goal]
        self.meet_idx = None
        self.obstacles = obstacles or []
        self.frames = []  # 记录每步生长数据（动画帧）

    # ---------------- 基本函数 ----------------
    def sample_free(self):
        if random.random() < self.goal_bias:
            return self.goal.pos.copy()
        return np.array([random.uniform(self.x_min, self.x_max),
                         random.uniform(self.y_min, self.y_max)], dtype=float)

    def steer(self, q_near, q_rand):
        direction = q_rand - q_near
        dist = np.linalg.norm(direction)
        if dist < 1e-9:
            return q_near.copy()
        return q_near + (self.step_size / dist) * direction

    def is_collision_free(self, p1, p2):
        for (ox, oy, r) in self.obstacles:
            v1 = np.array(p1)
            v2 = np.array(p2)
            v = v2 - v1
            w = np.array([ox, oy]) - v1
            if np.linalg.norm(v) < 1e-6:
                continue
            t = np.clip(np.dot(w, v) / np.dot(v, v), 0.0, 1.0)
            closest = v1 + t * v
            if np.linalg.norm(closest - np.array([ox, oy])) <= r:
                return False
        return True

    def extend(self, tree, q_target):
        dists = [np.linalg.norm(nd.pos - q_target) for nd in tree]
        idx_near = int(np.argmin(dists))
        q_near = tree[idx_near].pos
        q_new = self.steer(q_near, q_target)
        if not self.is_collision_free(q_near, q_new):
            return False
        new_node = Node(q_new, parent=idx_near)
        tree.append(new_node)
        # ✅ 记录帧数据
        self.frames.append(("A" if tree is self.tree_a else "B", (q_near, q_new)))
        return np.linalg.norm(q_new - q_target) < self.step_size

    def connect(self, tree, q_target):
        prev_size = len(tree)
        while True:
            reached = self.extend(tree, q_target)
            if len(tree) == prev_size:
                return False, None
            prev_size = len(tree)
            if reached:
                return True, len(tree) - 1
            if len(tree) >= 2 and np.allclose(tree[-1].pos, tree[-2].pos):
                return False, None

    def swap_trees(self):
        self.tree_a, self.tree_b = self.tree_b, self.tree_a

    def trace_path(self):
        if not self.meet_idx:
            return None
        idx_a, idx_b = self.meet_idx
        path_a, path_b = [], []
        node = self.tree_a[idx_a]
        while node.parent != -1:
            path_a.append(node.pos)
            node = self.tree_a[node.parent]
        path_a.append(node.pos)
        node = self.tree_b[idx_b]
        while node.parent != -1:
            path_b.append(node.pos)
            node = self.tree_b[node.parent]
        path_b.append(node.pos)
        return np.array(list(reversed(path_a)) + path_b)

    # ---------------- 主算法 ----------------
    def plan(self):
        for i in range(self.max_iters):
            q_rand = self.sample_free()
            self.extend(self.tree_a, q_rand)
            q_new = self.tree_a[-1].pos

            ok, idx_b = self.connect(self.tree_b, q_new)
            if ok:
                idx_a = len(self.tree_a) - 1
                dist = np.linalg.norm(self.tree_a[idx_a].pos - self.tree_b[idx_b].pos)
                if dist < self.goal_radius:
                    self.meet_idx = (idx_a, idx_b)
                    print(f"✅ 两棵树在迭代 {i} 次后成功相遇！距离={dist:.3f}")
                    return True
            self.swap_trees()
        print("❌ 未找到连接路径")
        return False

    # ---------------- 动态动画 ----------------
    def animate(self, gif_name="rrt_connect_path.gif"):
        """生成双树生长 + 红线路径执行 动画"""
        fig, ax = plt.subplots(figsize=(6, 6))
        ax.set_xlim(self.x_min, self.x_max)
        ax.set_ylim(self.y_min, self.y_max)
        ax.set_aspect('equal', 'box')
        ax.set_title("RRT-Connect Path Execution")

        # 绘制障碍物
        for (ox, oy, r) in self.obstacles:
            circle = plt.Circle((ox, oy), r, color='gray', alpha=0.5)
            ax.add_patch(circle)

        # 起点目标
        ax.scatter(self.start.pos[0], self.start.pos[1], c='green', s=60, label='Start')
        ax.scatter(self.goal.pos[0], self.goal.pos[1], c='red', s=60, label='Goal')
        ax.legend(loc='upper left')

        # 动态线对象
        line_a, = ax.plot([], [], color='blue', lw=1)
        line_b, = ax.plot([], [], color='orange', lw=1)
        line_path, = ax.plot([], [], 'r-', lw=2.5)

        xs_a, ys_a, xs_b, ys_b = [], [], [], []

        def init():
            return line_a, line_b, line_path

        def update(frame_idx):
            """每一帧：画出一段树枝或一段路径"""
            # 先绘制双树扩展
            if frame_idx < len(self.frames):
                who, (p1, p2) = self.frames[frame_idx]
                if who == "A":
                    xs_a.extend([p1[0], p2[0], np.nan])
                    ys_a.extend([p1[1], p2[1], np.nan])
                else:
                    xs_b.extend([p1[0], p2[0], np.nan])
                    ys_b.extend([p1[1], p2[1], np.nan])
                line_a.set_data(xs_a, ys_a)
                line_b.set_data(xs_b, ys_b)
            # 最后阶段：逐步绘制红色路径
            elif self.meet_idx:
                path = self.trace_path()
                k = frame_idx - len(self.frames)
                if k >= len(path):
                    k = len(path) - 1
                line_path.set_data(path[:k, 0], path[:k, 1])
            return line_a, line_b, line_path

        # 路径慢慢走的动画帧数
        path_frames = len(self.trace_path()) + 20 if self.meet_idx else 0
        total_frames = len(self.frames) + path_frames

        anim = FuncAnimation(fig, update, init_func=init,
                             frames=total_frames, interval=30, blit=True)
        print("🎞 正在生成动画...")
        anim.save(gif_name, writer=PillowWriter(fps=30))
        print(f"✅ 动画已保存为 {gif_name}")
        plt.close(fig)


# ---------------- 主程序 ----------------
if __name__ == "__main__":
    obstacles = [
        (4.0, 5.0, 0.8),
        (6.5, 6.0, 1.0),
        (3.0, 8.0, 0.6),
        (7.5, 3.5, 0.9),
    ]

    planner = RRT_Connect(
        start=[1, 1],
        goal=[9, 9],
        step_size=0.35,
        goal_radius=0.15,
        max_iters=2000,
        obstacles=obstacles
    )

    success = planner.plan()
    if success:
        planner.animate("03_rrt_connect_demo.gif")
