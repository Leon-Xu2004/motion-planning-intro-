# rrt_star.py
import numpy as np
import random
import matplotlib.pyplot as plt

class Node:
    def __init__(self, pos, parent=None, cost=0.0):
        self.pos = np.asarray(pos, dtype=float)
        self.parent = parent
        self.cost = cost   # 从起点到此节点的累计代价


class RRT_Star:
    def __init__(self, start, goal,
                 step_size=0.3, goal_radius=0.2, max_iters=1000,
                 x_range=(0,10), y_range=(0,10), obstacles=None):
        self.start = Node(start)
        self.goal = Node(goal)
        self.step_size = step_size
        self.goal_radius = goal_radius
        self.max_iters = max_iters
        self.x_min, self.x_max = x_range
        self.y_min, self.y_max = y_range
        self.obstacles = obstacles or []
        self.tree = [self.start]

    # --------------------- 基础函数 ---------------------
    def sample_free(self):
        """随机采样一个无碰点（目前不检测障碍）"""
        x = random.uniform(self.x_min, self.x_max)
        y = random.uniform(self.y_min, self.y_max)
        return np.array([x, y], dtype=float)

    def steer(self, q_near, q_rand):
        """从 q_near 朝 q_rand 前进 step_size"""
        direction = q_rand - q_near
        dist = np.linalg.norm(direction)
        if dist < 1e-9:      # 避免除零
            return q_near.copy()
        if dist <= self.step_size:
            return q_rand.copy()
        return q_near + (self.step_size / dist) * direction

    def nearest(self, q_rand):
        """返回树中距离 q_rand 最近的节点及其索引"""
        dists = [np.linalg.norm(nd.pos - q_rand) for nd in self.tree]
        idx_near = int(np.argmin(dists))
        return self.tree[idx_near], idx_near

    def is_collision_free(self, p1, p2):
        """判断线段 p1→p2 是否避开所有圆形障碍"""
        for (ox, oy, r) in self.obstacles:
            v1 = np.array(p1)
            v2 = np.array(p2)
            v = v2 - v1
            w = np.array([ox, oy]) - v1
            if np.linalg.norm(v) < 1e-9:
                continue
            t = np.clip(np.dot(w, v) / np.dot(v, v), 0.0, 1.0)
            closest = v1 + t * v
            if np.linalg.norm(closest - np.array([ox, oy])) <= r:
                return False
        return True

    # --------------------- RRT* 核心 ---------------------
    def get_near_nodes(self, q_new, radius=1.0):
        """返回半径内的所有邻近节点索引"""
        near_idx = []
        for i, node in enumerate(self.tree):
            if np.linalg.norm(node.pos - q_new) <= radius:
                near_idx.append(i)
        return near_idx

    def choose_parent(self, q_new, near_idx):
        """在邻近节点中选择总代价最小的父节点"""
        best_parent = None
        best_cost = float('inf')
        best_idx = None

        for i in near_idx:
            node = self.tree[i]
            if self.is_collision_free(node.pos, q_new):
                cost = node.cost + np.linalg.norm(node.pos - q_new)
                if cost < best_cost:
                    best_cost = cost
                    best_parent = node
                    best_idx = i

        return best_parent, best_idx, best_cost

    def rewire(self, new_node, near_idx):
        """尝试让邻居通过新节点变得更优"""
        for i in near_idx:
            node = self.tree[i]
            new_cost = new_node.cost + np.linalg.norm(new_node.pos - node.pos)
            if new_cost < node.cost and self.is_collision_free(new_node.pos, node.pos):
                node.parent = len(self.tree) - 1  # 指向新节点
                node.cost = new_cost

    def plan(self):
        """执行 RRT* 主规划"""
        for it in range(self.max_iters):
            q_rand = self.sample_free()
            q_near, idx_near = self.nearest(q_rand)
            q_new = self.steer(q_near.pos, q_rand)

            # 碰撞检测
            if not self.is_collision_free(q_near.pos, q_new):
                continue

            # 搜索邻域并选择最优父节点
            near_idx = self.get_near_nodes(q_new, radius=1.0)
            best_parent, best_idx, best_cost = self.choose_parent(q_new, near_idx)

            if best_parent is None:  # 如果没有可行父节点
                best_parent = q_near
                best_idx = idx_near
                best_cost = q_near.cost + np.linalg.norm(q_new - q_near.pos)

            # 添加新节点
            new_node = Node(q_new, parent=best_idx, cost=best_cost)
            self.tree.append(new_node)

            # 尝试重连邻居
            self.rewire(new_node, near_idx)

            # 目标检测
            if np.linalg.norm(q_new - self.goal.pos) <= self.goal_radius:
                print(f"✅ 在迭代 {it} 次后找到可行路径")
                self.goal.parent = len(self.tree) - 1
                self.goal.cost = new_node.cost + np.linalg.norm(q_new - self.goal.pos)
                return True

        print("❌ 未找到路径")
        return False

    # --------------------- 路径回溯与可视化 ---------------------
    def trace_path(self):
        """回溯生成最终路径（带安全检查）"""
        if self.goal.parent is None:
            print("⚠️ 未找到可回溯路径（goal.parent=None）")
            return None

        path = [self.goal.pos.copy()]
        node = self.tree[self.goal.parent]

        while node.parent is not None:
            path.append(node.pos.copy())
            node = self.tree[node.parent]

        path.append(self.start.pos.copy())
        path.reverse()
        return np.array(path)

    def visualize_path(self, path):
        fig, ax = plt.subplots(figsize=(6,6))
        ax.set_xlim(self.x_min, self.x_max)
        ax.set_ylim(self.y_min, self.y_max)
        ax.set_aspect('equal', 'box')

        for (ox, oy, r) in self.obstacles:
            ax.add_patch(plt.Circle((ox, oy), r, color='gray', alpha=0.4))
        ax.scatter(*self.start.pos, c='green', s=60, label='Start')
        ax.scatter(*self.goal.pos, c='red', s=60, label='Goal')

        for node in self.tree:
            if node.parent is not None:
                parent = self.tree[node.parent]
                ax.plot([node.pos[0], parent.pos[0]],
                        [node.pos[1], parent.pos[1]], 'b-', lw=0.5)

        if path is not None:
            ax.plot(path[:,0], path[:,1], 'r-', lw=2.0, label='Path')
        ax.legend()
        plt.show()

    # --------------------- 动画模式 ---------------------
    def animate(self, gif_name="rrt_star_fast.gif", use_ffmpeg=True, max_frames=400):
        """生成快速版 RRT* 动画（自动判断是否找到路径）"""
        from matplotlib.animation import FuncAnimation, PillowWriter, FFMpegWriter
        import time

        fig, ax = plt.subplots(figsize=(6, 6))
        ax.set_xlim(self.x_min, self.x_max)
        ax.set_ylim(self.y_min, self.y_max)
        ax.set_aspect("equal", "box")
        ax.set_title("RRT* Path Planning (Fast Mode)")

        for (ox, oy, r) in self.obstacles:
            ax.add_patch(plt.Circle((ox, oy), r, color="gray", alpha=0.4))
        ax.scatter(*self.start.pos, c="green", s=60, label="Start")
        ax.scatter(*self.goal.pos, c="red", s=60, label="Goal")
        ax.legend(loc="upper left")

        line_tree, = ax.plot([], [], "b-", lw=0.6)
        line_path, = ax.plot([], [], "r-", lw=2)

        edges_x, edges_y = [], []
        frames = []
        t0 = time.time()
        found = False

        # --- 树生长循环 ---
        for it in range(self.max_iters):
            q_rand = self.sample_free()
            q_near, idx_near = self.nearest(q_rand)
            q_new = self.steer(q_near.pos, q_rand)
            if not self.is_collision_free(q_near.pos, q_new):
                continue

            near_idx = self.get_near_nodes(q_new, radius=1.0)
            best_parent, best_idx, best_cost = self.choose_parent(q_new, near_idx)
            if best_parent is None:
                best_parent, best_idx, best_cost = q_near, idx_near, \
                    q_near.cost + np.linalg.norm(q_new - q_near.pos)

            new_node = Node(q_new, parent=best_idx, cost=best_cost)
            self.tree.append(new_node)
            self.rewire(new_node, near_idx)

            edges_x += [q_near.pos[0], q_new[0], np.nan]
            edges_y += [q_near.pos[1], q_new[1], np.nan]
            frames.append((edges_x.copy(), edges_y.copy()))

            if np.linalg.norm(q_new - self.goal.pos) <= self.goal_radius:
                self.goal.parent = len(self.tree) - 1
                found = True
                break

            if len(frames) >= max_frames:
                break

        print(f"🕒 收集 {len(frames)} 帧，用时 {time.time()-t0:.2f}s")

        # --- 回溯路径 ---
        path = self.trace_path() if found else None

        # --- 动画函数 ---
        def init():
            line_tree.set_data([], [])
            line_path.set_data([], [])
            return line_tree, line_path

        def update(i):
            if i < len(frames):
                x, y = frames[i]
                line_tree.set_data(x, y)
            elif path is not None:
                k = i - len(frames)
                k = min(k, len(path))
                line_path.set_data(path[:k, 0], path[:k, 1])
            return line_tree, line_path

        total_frames = len(frames) + (len(path) if path is not None else 0)
        anim = FuncAnimation(fig, update, init_func=init,
                             frames=total_frames, interval=25, blit=True)

        print("🎞 正在生成动画...")
        if use_ffmpeg:
            writer = FFMpegWriter(fps=30)
            out_file = gif_name.replace(".gif", ".mp4")
        else:
            writer = PillowWriter(fps=30)
            out_file = gif_name
        anim.save(out_file, writer=writer)
        print(f"✅ 动画已保存为 {out_file}")
        plt.close(fig)


# --------------------- 主程序入口 ---------------------
if __name__ == "__main__":
    obstacles = [
        (4.0, 5.0, 0.8),
        (6.5, 6.0, 1.0),
        (3.0, 8.0, 0.6),
        (7.5, 3.5, 0.9),
    ]
    planner = RRT_Star(
        start=[1,1],
        goal=[9,9],
        step_size=0.35,
        goal_radius=0.3,
        max_iters=1500,
        obstacles=obstacles
    )
    planner.animate("04_rrt_star_demo.gif", use_ffmpeg=False, max_frames=400)
