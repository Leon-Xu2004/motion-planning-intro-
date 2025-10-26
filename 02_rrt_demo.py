import numpy as np
import matplotlib.pyplot as plt
import random
from matplotlib.animation import FuncAnimation, PillowWriter

class Node:
    """RRT 树的节点：pos 是二维坐标，parent 是父节点在列表中的索引（根节点为 -1）"""
    def __init__(self, pos, parent=-1):
        self.pos = np.asarray(pos, dtype=float)
        self.parent = parent


class RRT:
    """RRT 主类：负责整个树的生长与路径搜索"""
    def __init__(self, start, goal,
                 step_size=0.4, goal_radius=0.3, goal_bias=0.1, max_iters=1000,
                 x_range=(0.0, 10.0), y_range=(0.0, 10.0)):
        self.start = Node(start)
        self.goal = Node(goal)
        self.step_size = step_size
        self.goal_bias = goal_bias
        self.goal_radius = goal_radius
        self.max_iters = max_iters
        self.x_min, self.x_max = x_range
        self.y_min, self.y_max = y_range
        self.nodes = [self.start]  # 初始化树，仅含起点

    # ---------------- 基本函数 ----------------
    def sample_free(self):
        """采样一个随机点（带目标偏置）"""
        if random.random() < self.goal_bias:
            return self.goal.pos.copy()
        x = random.uniform(self.x_min, self.x_max)
        y = random.uniform(self.y_min, self.y_max)
        return np.asarray([x, y], dtype=float)

    def nearest(self, q_rand):
        """找到树中距离 q_rand 最近的节点"""
        dists = [np.linalg.norm(node.pos - q_rand) for node in self.nodes]
        idx = int(np.argmin(dists))
        return idx, self.nodes[idx]

    def steer(self, q_near, q_rand):
        """从 q_near 朝 q_rand 方向走一步"""
        direction = q_rand - q_near
        dist = np.linalg.norm(direction)
        if dist < 1e-9:
            return q_near.copy()
        return q_near + (self.step_size / dist) * direction

    # ---------------- 主算法 ----------------
    def plan(self):
        """运行 RRT 主循环，构建随机树"""
        for i in range(self.max_iters):
            q_rand = self.sample_free()
            idx_near, node_near = self.nearest(q_rand)
            q_new = self.steer(node_near.pos, q_rand)
            new_node = Node(q_new, parent=idx_near)
            self.nodes.append(new_node)

            if i % 200 == 0:
                print(f"iter={i}, nodes={len(self.nodes)}")

            # 检查是否到达目标区域
            if np.linalg.norm(q_new - self.goal.pos) <= self.goal_radius:
                print(f"✅ Goal reached at iter={i}, node={len(self.nodes)}")
                break

        print("RRT search finished!")
        self.draw_tree()

    # ---------------- 静态可视化 ----------------
    def draw_tree(self):
        """绘制静态 RRT 树"""
        plt.figure(figsize=(6, 6))
        plt.xlim(self.x_min, self.x_max)
        plt.ylim(self.y_min, self.y_max)
        plt.gca().set_aspect('equal', adjustable='box')

        # 画所有树枝
        for node in self.nodes:
            if node.parent != -1:
                parent = self.nodes[node.parent]
                plt.plot([parent.pos[0], node.pos[0]],
                         [parent.pos[1], node.pos[1]],
                         color='blue', linewidth=0.8, alpha=0.6)

        # 起点和目标
        plt.scatter(self.start.pos[0], self.start.pos[1], c='green', s=60, label='Start', zorder=3)
        plt.scatter(self.goal.pos[0], self.goal.pos[1], c='red', s=60, label='Goal', zorder=3)
        plt.legend(loc='upper left')
        plt.title("RRT Tree Growth (Static View)")
        plt.show()

    # ---------------- 动态动画 ----------------
    def animate(self, gif_name="rrt_growth.gif"):
        """生成 GIF 动画展示树的生长过程"""
        fig, ax = plt.subplots(figsize=(6, 6))
        ax.set_xlim(self.x_min, self.x_max)
        ax.set_ylim(self.y_min, self.y_max)
        ax.set_aspect('equal', 'box')
        ax.set_title("RRT Growth Animation")

        # 起点与终点
        ax.scatter(self.start.pos[0], self.start.pos[1], c='green', s=60, label='Start')
        ax.scatter(self.goal.pos[0], self.goal.pos[1], c='red', s=60, label='Goal')
        ax.legend(loc='upper left')

        # 树枝绘制对象
        tree_lines, = ax.plot([], [], color='blue', lw=1, alpha=0.8)

        # 展平所有边（使用 NaN 分隔线段）
        xs, ys = [], []
        for node in self.nodes:
            if node.parent != -1:
                parent = self.nodes[node.parent]
                xs += [parent.pos[0], node.pos[0], np.nan]
                ys += [parent.pos[1], node.pos[1], np.nan]

        def init():
            tree_lines.set_data([], [])
            return tree_lines,

        def update(frame):
            tree_lines.set_data(xs[:3 * frame], ys[:3 * frame])
            return tree_lines,

        anim = FuncAnimation(fig, update, init_func=init,
                             frames=len(self.nodes), interval=30, blit=True)

        print("正在保存 GIF，请稍候...")
        anim.save(gif_name, writer=PillowWriter(fps=30))
        print(f"动画已保存为 {gif_name}")
        plt.close(fig)


# 主程序入口
if __name__ == "__main__":
    rrt = RRT(start=[1, 1], goal=[9, 9],
              step_size=0.3, max_iters=300,
              goal_radius=0.3, goal_bias=0.1)
    rrt.plan()
    rrt.animate("rrt_demo.gif")
