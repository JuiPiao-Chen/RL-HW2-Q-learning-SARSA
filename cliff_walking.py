"""
HW2: Q-learning 與 SARSA 演算法之比較研究
環境：Cliff Walking (4x12 Gridworld)
"""

import numpy as np
import matplotlib.pyplot as plt
from collections import defaultdict

# ============================================================
# 環境定義：Cliff Walking (4 x 12)
# ============================================================
class CliffWalkingEnv:
    """
    4x12 格子世界
    - 起點 (3, 0)  左下角
    - 終點 (3, 11) 右下角
    - 懸崖 (3, 1) ~ (3, 10)
    - 動作: 0=上, 1=下, 2=左, 3=右
    """
    def __init__(self, rows=4, cols=12):
        self.rows = rows
        self.cols = cols
        self.start = (3, 0)
        self.goal = (3, 11)
        self.cliff = [(3, c) for c in range(1, 11)]
        self.state = self.start

    def reset(self):
        self.state = self.start
        return self.state

    def step(self, action):
        r, c = self.state
        if action == 0:    # 上
            r = max(r - 1, 0)
        elif action == 1:  # 下
            r = min(r + 1, self.rows - 1)
        elif action == 2:  # 左
            c = max(c - 1, 0)
        elif action == 3:  # 右
            c = min(c + 1, self.cols - 1)

        next_state = (r, c)

        if next_state in self.cliff:
            self.state = self.start
            return self.start, -100, False
        elif next_state == self.goal:
            return next_state, -1, True
        else:
            self.state = next_state
            return next_state, -1, False

    def get_all_states(self):
        return [(r, c) for r in range(self.rows) for c in range(self.cols)]


# ============================================================
# epsilon-greedy 策略
# ============================================================
def epsilon_greedy(Q, state, epsilon, n_actions=4):
    if np.random.random() < epsilon:
        return np.random.randint(n_actions)
    else:
        q_values = [Q[(state, a)] for a in range(n_actions)]
        return np.argmax(q_values)


# ============================================================
# Q-learning (Off-policy)
# ============================================================
def q_learning(env, episodes=500, alpha=0.5, gamma=0.9, epsilon=0.1):
    Q = defaultdict(float)
    rewards_per_episode = []

    for ep in range(episodes):
        state = env.reset()
        total_reward = 0

        while True:
            action = epsilon_greedy(Q, state, epsilon)
            next_state, reward, done = env.step(action)
            total_reward += reward

            # Q-learning 更新：使用 max_a Q(s', a)
            best_next = max([Q[(next_state, a)] for a in range(4)])
            Q[(state, action)] += alpha * (reward + gamma * best_next - Q[(state, action)])

            state = next_state
            if done:
                break

        rewards_per_episode.append(total_reward)

    return Q, rewards_per_episode


# ============================================================
# SARSA (On-policy)
# ============================================================
def sarsa(env, episodes=500, alpha=0.5, gamma=0.9, epsilon=0.1):
    Q = defaultdict(float)
    rewards_per_episode = []

    for ep in range(episodes):
        state = env.reset()
        action = epsilon_greedy(Q, state, epsilon)
        total_reward = 0

        while True:
            next_state, reward, done = env.step(action)
            total_reward += reward

            # SARSA 更新：使用實際選擇的 a'
            next_action = epsilon_greedy(Q, next_state, epsilon)
            Q[(state, action)] += alpha * (reward + gamma * Q[(next_state, next_action)] - Q[(state, action)])

            state = next_state
            action = next_action
            if done:
                break

        rewards_per_episode.append(total_reward)

    return Q, rewards_per_episode


# ============================================================
# 繪製學習曲線（多次平均）
# ============================================================
def smooth(data, window=10):
    """簡單移動平均平滑"""
    smoothed = np.copy(data)
    for i in range(len(data)):
        start = max(0, i - window)
        smoothed[i] = np.mean(data[start:i+1])
    return smoothed

def plot_rewards(sarsa_rewards, qlearning_rewards, n_runs, filename='reward_comparison.png'):
    sarsa_avg = np.mean(sarsa_rewards, axis=0)
    qlearning_avg = np.mean(qlearning_rewards, axis=0)

    sarsa_smooth = smooth(sarsa_avg, window=10)
    qlearning_smooth = smooth(qlearning_avg, window=10)

    plt.figure(figsize=(8, 6))
    plt.plot(sarsa_smooth, label='SARSA', color='cyan', linewidth=2)
    plt.plot(qlearning_smooth, label='Q-learning', color='red', linewidth=2)
    plt.xlabel('Episodes', fontsize=12)
    plt.ylabel('Reward Sum for Episode', fontsize=12)
    plt.title(f'SARSA Vs. Q-Learning Cliff Walking\nEpsilon=0.1, Alpha=0.5, Gamma=1.0\n(averaged over {n_runs} runs)', fontsize=13)
    plt.legend(fontsize=11)
    plt.ylim(-100, 0)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(filename, dpi=120)
    plt.close()
    print(f"學習曲線已儲存至 {filename}")


# ============================================================
# 繪製策略圖
# ============================================================
def plot_policy(Q, title, filename, rows=4, cols=12):
    action_arrows = {0: '\u2191', 1: '\u2193', 2: '\u2190', 3: '\u2192'}  # 上下左右

    fig, ax = plt.subplots(figsize=(12, 3.5))
    ax.set_xlim(0, cols)
    ax.set_ylim(0, rows)
    ax.set_aspect('equal')
    ax.set_title(title, fontsize=14, fontweight='bold')

    for r in range(rows):
        for c in range(cols):
            state = (r, c)
            # 繪製格子
            if state == (3, 0):
                color = '#d4edda'
                ax.text(c + 0.5, rows - r - 0.8, 'Start', ha='center', va='center', fontsize=7, color='green')
            elif state == (3, 11):
                color = '#d4edda'
                ax.text(c + 0.5, rows - r - 0.8, 'Goal', ha='center', va='center', fontsize=7, color='green')
            elif state in [(3, cc) for cc in range(1, 11)]:
                color = '#aed6f1'
                ax.add_patch(plt.Rectangle((c, rows - r - 1), 1, 1, fill=True, facecolor=color, edgecolor='black'))
                ax.text(c + 0.5, rows - r - 0.5, 'Cliff', ha='center', va='center', fontsize=7, color='gray')
                continue
            else:
                color = 'white'

            ax.add_patch(plt.Rectangle((c, rows - r - 1), 1, 1, fill=True, facecolor=color, edgecolor='black'))

            # 顯示最佳動作箭頭
            q_values = [Q[(state, a)] for a in range(4)]
            best_action = np.argmax(q_values)
            ax.text(c + 0.5, rows - r - 0.5, action_arrows[best_action],
                    ha='center', va='center', fontsize=16, fontweight='bold')

    ax.set_xticks([])
    ax.set_yticks([])
    plt.tight_layout()
    plt.savefig(filename, dpi=100)
    plt.close()
    print(f"策略圖已儲存至 {filename}")


# ============================================================
# 提取最佳路徑
# ============================================================
def extract_path(Q, env):
    state = env.reset()
    path = [state]
    max_steps = 100
    for _ in range(max_steps):
        q_values = [Q[(state, a)] for a in range(4)]
        action = np.argmax(q_values)
        next_state, _, done = env.step(action)
        path.append(next_state)
        state = next_state
        if done:
            break
    return path


# ============================================================
# 主程式
# ============================================================
if __name__ == '__main__':
    # 參數設定
    EPISODES = 500
    ALPHA = 0.5
    GAMMA = 1.0
    EPSILON = 0.1
    N_RUNS = 50

    print("=" * 60)
    print("HW2: Q-learning 與 SARSA 演算法比較")
    print(f"參數: episodes={EPISODES}, alpha={ALPHA}, gamma={GAMMA}, epsilon={EPSILON}")
    print(f"平均次數: {N_RUNS} runs")
    print("=" * 60)

    # 多次實驗取平均
    all_sarsa_rewards = []
    all_qlearning_rewards = []

    for run in range(N_RUNS):
        if (run + 1) % 10 == 0:
            print(f"  Run {run + 1}/{N_RUNS}")

        env_s = CliffWalkingEnv()
        env_q = CliffWalkingEnv()

        Q_sarsa, sarsa_r = sarsa(env_s, EPISODES, ALPHA, GAMMA, EPSILON)
        Q_qlearn, qlearn_r = q_learning(env_q, EPISODES, ALPHA, GAMMA, EPSILON)

        all_sarsa_rewards.append(sarsa_r)
        all_qlearning_rewards.append(qlearn_r)

    # 保留最後一次的 Q 表用於策略視覺化
    print("\n繪製結果...")

    # 1. 繪製學習曲線
    plot_rewards(all_sarsa_rewards, all_qlearning_rewards, N_RUNS)

    # 2. 繪製策略圖
    plot_policy(Q_qlearn, 'Q-learning Policy', 'policy_qlearning.png')
    plot_policy(Q_sarsa, 'SARSA Policy', 'policy_sarsa.png')

    # 3. 提取並印出最佳路徑
    env_path = CliffWalkingEnv()
    q_path = extract_path(Q_qlearn, env_path)
    env_path2 = CliffWalkingEnv()
    s_path = extract_path(Q_sarsa, env_path2)

    print("\n" + "=" * 60)
    print("結果分析")
    print("=" * 60)

    print(f"\nQ-learning 最終路徑 (步數: {len(q_path)-1}):")
    print(f"  路徑: {q_path}")

    print(f"\nSARSA 最終路徑 (步數: {len(s_path)-1}):")
    print(f"  路徑: {s_path}")

    # 計算平均收斂獎勵（最後 100 回合）
    sarsa_final = np.mean([np.mean(r[-100:]) for r in all_sarsa_rewards])
    qlearn_final = np.mean([np.mean(r[-100:]) for r in all_qlearning_rewards])

    print(f"\n最後 100 回合平均獎勵:")
    print(f"  SARSA:      {sarsa_final:.2f}")
    print(f"  Q-learning: {qlearn_final:.2f}")

    print("\n" + "=" * 60)
    print("理論分析摘要")
    print("=" * 60)
    print("""
Q-learning (Off-policy):
  - 更新規則: Q(s,a) <- Q(s,a) + α[r + γ·max_a'Q(s',a') - Q(s,a)]
  - 使用下一狀態的最大 Q 值進行更新，不考慮實際採取的動作
  - 傾向學到理論最優路徑（沿著懸崖邊走），但訓練時因探索可能掉落懸崖
  - 收斂後的貪婪策略是最短路徑（步數最少）

SARSA (On-policy):
  - 更新規則: Q(s,a) <- Q(s,a) + α[r + γ·Q(s',a') - Q(s,a)]
  - 使用實際選擇的下一個動作進行更新，反映了 ε-greedy 探索的影響
  - 學到較安全的路徑（遠離懸崖），因為它考慮了探索時可能掉落的風險
  - 訓練過程中累積獎勵更高且更穩定

結論:
  1. 收斂速度: SARSA 收斂較快且獎勵更高（約 -20 vs -50）
  2. 穩定性:   SARSA 較穩定，Q-learning 波動較大
  3. 策略選擇:
     - 需要最優策略且可承受訓練風險 → Q-learning
     - 需要安全穩定的學習過程 → SARSA
     - 探索代價高的實際應用（如機器人） → SARSA
""")

    print("所有結果已儲存完成！")
