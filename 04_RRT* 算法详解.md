> **RRT***：Rapidly-exploring Random Tree Star ——  
> 一种在采样空间中渐进逼近最优解的路径规划算法。

---

# 一、从 $RRT$ 到 $RRT^*$

## 1）$RRT$（快速扩展随机树）

- 随机采样一个点 `q_rand`
- 找到树中最近的节点 `q_near`
- 沿着方向前进一个步长得到 `q_new` 
- 连接 `q_near → q_new`

这样树会不断生长，直到碰到目标区域。  
但是 **RRT 只是“可行”解**，不是最优路径。

---

## 2）$RRT^*$：在生长过程中逐步“优化”

相比 $RRT$，多了两步：

1. **选择最优父节点 (`choose_parent`)**  
    让新节点$q_new$ 连接到“代价最小”的父节点；
2. **重连邻居 (`rewire`)**  
    看看附近节点是否能“通过新节点更便宜地到达”，如果可以，就改父节点。

这样树的结构会不断调整，路径越来越短 ——  这就是“**渐进最优性**”（Asymptotic Optimality）。

---

## 二、$RRT^*$ 的核心公式与概念解释

## 1）距离函数
$$d(a,b) = \| a - b \|$$

---

## 2）树的扩展 (Steer)

从 $q_{near}$ 朝 $q_{rand}$ 走一步：

$$(q_{rand}−q_{near})q_{new} = q_{near} + \frac{\delta}{‖q_{rand} - q_{near}‖}$$

其中：
- $\delta = step_{size}$ （步长）

---

### 3️⃣ 邻域半径 (Near Neighbors)

理论上，随着节点数增加，$RRT^*$ 的邻域半径 $r(n)$ 会逐渐缩小：
$$r(n) = \min \big(\eta, \gamma \sqrt{\frac{\log n}{n}} \big)$$
含义：

- $\gamma$ 是常数（控制邻域大小）；
- $\eta$ 是上限（防止半径过大）；
- $n$ 是当前树的节点数；
- $\frac{\log n}{n}$ 让邻域随节点密度自适应变小。

简单理解：

> 节点越多 → 树越密 → 不需要看那么远的邻居。

---

### 4）最优父节点选择 (Choose Parent)

对于每个邻居节点 $q_i$，计算通过它到达新节点的总代价：
$$C_i = cost(q_i) + d(q_i, q_{new})$$

选取代价最小的节点作为父节点：
$$q_{parent} = \arg \min_{q_i \in \text{Near}(q_{new})}$$

---

## 5）重连邻居 (Rewire)

$RRT^*$ 的灵魂操作：

> **看看邻居节点能否“通过新节点更便宜地到达”。**

如果可以：

若$$cost(q_{new}) + d(q_{new}, q_i) < cost(q_i) \Rightarrow q_i.parent = q_{new}
$$
---

## 三、代码运行结果

![[04_rrt_star_demo.gif]]