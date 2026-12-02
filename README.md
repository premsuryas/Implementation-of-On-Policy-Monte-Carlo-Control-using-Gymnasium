# Implementation-of-On-Policy-Monte-Carlo-Control-using-Gymnasium


## Aim

To implement **Monte Carlo Control** using the Gymnasium `FrozenLake-v1` environment and learn an improved policy by estimating the action-value function from complete episodes.



## Problem Statement

The `FrozenLake-v1` environment consists of frozen tiles, holes, a start state, and a goal state. The agent must learn a policy that helps it reach the goal while avoiding holes.

The objective of this experiment is to:

1. Generate complete episodes using the Gymnasium environment.
2. Estimate the action-value function $Q(s,a)$ using Monte Carlo returns.
3. Use epsilon-greedy action selection for exploration and exploitation.
4. Improve the policy based on the learned Q-values.
5. Display the final Q-table, estimated state-value function, learned policy, and learning curve.

=

## Software Requirements

```bash
pip install gymnasium numpy matplotlib
```

---

## ENVIRONMENT DESCRIPTION

The FrozenLake-v1 environment from the Gymnasium library is used for implementing Monte Carlo Control.

1. The environment consists of a 4 × 4 grid containing 16 states.

2. The agent starts at the upper-left corner and must reach the goal at the lower-right corner.

3. The grid contains safe frozen tiles, holes, a starting state, and a goal state.

4. The agent has four possible actions:
   0 – Left
   1 – Down
   2 – Right
   3 – Up

5. The environment is configured with is_slippery=False, making the movement deterministic.

6. The agent receives a reward of 1 when it reaches the goal and a reward of 0 for other transitions.

7. An episode terminates when the agent reaches the goal or falls into a hole.

8. A maximum of 100 steps is allowed per episode.

9. The environment is used to evaluate First-Visit Monte Carlo Control with fixed epsilon and variable/decaying epsilon exploration strategies.







## Theory

Monte Carlo methods learn from **complete episodes**. An episode is a sequence of states, actions, and rewards:

$$
S_0, A_0, R_1, S_1, A_1, R_2, \ldots, S_T
$$

The return from time step $t$ is:

$$
G_t = R_{t+1} + \gamma R_{t+2} + \gamma^2 R_{t+3} + \cdots
$$

Monte Carlo Control estimates the action-value function:

$$
Q(s,a)
$$

The incremental update rule is:

$$
Q(s,a) \leftarrow Q(s,a) + \alpha \left[G_t - Q(s,a)\right]
$$

Where:

| Symbol | Meaning |
|---|---|
| $s$ | Current state |
| $a$ | Action taken in state $s$ |
| $G_t$ | Return from time step $t$ |
| $Q(s,a)$ | Action-value estimate |
| $\alpha$ | Learning rate |
| $\gamma$ | Discount factor |

---

## Epsilon-Greedy Policy

Monte Carlo Control uses epsilon-greedy action selection.

With probability $\epsilon$, the agent explores by selecting a random action.

With probability $1 - \epsilon$, the agent exploits by selecting the action with the highest Q-value.

The greedy action is selected as:

$$
a = \arg\max_a Q(s,a)
$$

The final learned policy is:

$$
\pi(s) = \arg\max_a Q(s,a)
$$

---

## Algorithm
1. Initialize the Q-table with zeros and set the learning rate (α), discount factor (γ), and epsilon values.

2. Reset the FrozenLake environment and start a new episode.

3. Select actions using the epsilon-greedy strategy to balance exploration and exploitation.

4. Generate a complete episode until the goal, failure, or maximum number of steps is reached.

5. Calculate the return (G) backward from the end of the episode using the discount factor γ.

6. Update the Q-value for each first-visited state-action pair using Q(s,a) = Q(s,a) + α[G − Q(s,a)].

7. Repeat the process for all episodes, keeping epsilon fixed or gradually decreasing it, and finally extract the greedy policy and evaluate the learning performance.

## Python Program

-------------------------------------------------
#### Monte Carlo Control


```python
import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt

# -------------------------------------------------
# Create Environment
# -------------------------------------------------

env = gym.make("FrozenLake-v1", is_slippery=False)

n_states = env.observation_space.n
n_actions = env.action_space.n
print("NAME: PREMKUMAR S\nREG NO: 212223240125")
print("Number of states:", n_states)
print("Number of actions:", n_actions)

# -------------------------------------------------
# Hyperparameters
# -------------------------------------------------

num_episodes = 20000
gamma = 0.99
alpha = 0.1
max_steps_per_episode = 100

# Fixed epsilon
fixed_epsilon = 0.9

# Variable / decaying epsilon
epsilon_start = 1.0
epsilon_min = 0.05
epsilon_decay = 0.9995

# -------------------------------------------------
# Epsilon-Greedy Action Selection
# -------------------------------------------------

def epsilon_greedy_action(Q, state, epsilon):
    if np.random.rand() < epsilon:
        return np.random.randint(n_actions)
    else:
        return np.argmax(Q[state])

# -------------------------------------------------
# Generate One Complete Episode
# -------------------------------------------------

def generate_episode(Q, epsilon):
    episode = []

    state, info = env.reset()

    for _ in range(max_steps_per_episode):
        action = epsilon_greedy_action(Q, state, epsilon)

        next_state, reward, terminated, truncated, info = env.step(action)

        episode.append((state, action, reward))
        state = next_state

        if terminated or truncated:
            break

    return episode

# -------------------------------------------------
# Monte Carlo Control
# -------------------------------------------------

def monte_carlo_control(epsilon_mode):
    Q = np.zeros((n_states, n_actions))
    episode_rewards = []

    if epsilon_mode == "fixed":
        epsilon = fixed_epsilon
    elif epsilon_mode == "variable":
        epsilon = epsilon_start
    else:
        raise ValueError("epsilon_mode must be 'fixed' or 'variable'")

    for episode_idx in range(num_episodes):

        # Generate complete episode
        episode = generate_episode(Q, epsilon)

        # Track total reward
        total_reward = sum(reward for _, _, reward in episode)
        episode_rewards.append(total_reward)

        # First-visit Monte Carlo update
        visited = set()
        G = 0.0

        for t in reversed(range(len(episode))):
            state, action, reward = episode[t]

            G = reward + gamma * G

            if (state, action) not in visited:
                visited.add((state, action))

                # Constant step-size Monte Carlo update
                Q[state, action] += alpha * (G - Q[state, action])

        # Decay epsilon only for variable-epsilon experiment
        if epsilon_mode == "variable":
            epsilon = max(
                epsilon_min,
                epsilon * epsilon_decay
            )

    return Q, episode_rewards

# -------------------------------------------------
# Run Fixed Epsilon Experiment
# -------------------------------------------------

print("Running Fixed Epsilon Monte Carlo Control...")

Q_fixed, rewards_fixed = monte_carlo_control("fixed")

print("Fixed epsilon experiment completed.")
print("Final epsilon:", fixed_epsilon)

# -------------------------------------------------
# Run Variable Epsilon Experiment
# -------------------------------------------------

print("Running Variable Epsilon Monte Carlo Control...")

Q_variable, rewards_variable = monte_carlo_control("variable")

print("Variable epsilon experiment completed.")
print("Minimum epsilon:", epsilon_min)

# -------------------------------------------------
# Extract Greedy Policies
# -------------------------------------------------

optimal_policy_fixed = np.argmax(Q_fixed, axis=1)
state_values_fixed = np.max(Q_fixed, axis=1)

optimal_policy_variable = np.argmax(Q_variable, axis=1)
state_values_variable = np.max(Q_variable, axis=1)

# -------------------------------------------------
# Policy Display
# -------------------------------------------------

def print_policy(policy, title):
    action_symbols = {
        0: "L",
        1: "D",
        2: "R",
        3: "U"
    }

    policy_grid = np.array(
        [action_symbols[action] for action in policy]
    ).reshape(4, 4)

    print("\n" + title)
    print(policy_grid)


def print_value_function(values, title):
    print("\n" + title)
    print(np.round(values.reshape(4, 4), 3))


print_policy(
    optimal_policy_fixed,
    "Learned Policy - Fixed Epsilon"
)

print_value_function(
    state_values_fixed,
    "Estimated State-Value Function - Fixed Epsilon"
)

print_policy(
    optimal_policy_variable,
    "Learned Policy - Variable Epsilon"
)

print_value_function(
    state_values_variable,
    "Estimated State-Value Function - Variable Epsilon"
)

# -------------------------------------------------
# Final Q-Tables
# -------------------------------------------------
print("NAME: PREM KUMAR S \nREG NO: 212223240125")

print("\nFinal Q-table - Fixed Epsilon:")
print(np.round(Q_fixed, 3))

print("\nFinal Q-table - Variable Epsilon:")
print(np.round(Q_variable, 3))

# -------------------------------------------------
# Final Performance
# -------------------------------------------------

last_n = 1000

average_reward_fixed = np.mean(rewards_fixed[-last_n:])
average_reward_variable = np.mean(rewards_variable[-last_n:])

success_rate_fixed = np.mean(
    np.array(rewards_fixed[-last_n:]) > 0
) * 100

success_rate_variable = np.mean(
    np.array(rewards_variable[-last_n:]) > 0
) * 100

print("==============================================")
print("             FINAL RESULTS")
print("==============================================")
print("NAME: PREM KUMAR S\nREG NO: 212223240125")
print(f"Fixed Epsilon ({fixed_epsilon}):")
print(f"  Average reward (last {last_n}): {average_reward_fixed:.4f}")
print(f"  Success rate (last {last_n}): {success_rate_fixed:.2f}%")

print("\nVariable Epsilon:")
print(f"  Epsilon range: {epsilon_start} -> {epsilon_min}")
print(f"  Average reward (last {last_n}): {average_reward_variable:.4f}")
print(f"  Success rate (last {last_n}): {success_rate_variable:.2f}%")

# -------------------------------------------------
# Moving Average Learning Curves
# -------------------------------------------------

window = 500

moving_fixed = np.convolve(
    rewards_fixed,
    np.ones(window) / window,
    mode="valid"
)

moving_variable = np.convolve(
    rewards_variable,
    np.ones(window) / window,
    mode="valid"
)

plt.figure(figsize=(9, 5))

plt.plot(
    moving_fixed,
    label=f"Fixed Epsilon (ε = {fixed_epsilon})"
)

plt.plot(
    moving_variable,
    label=f"Variable Epsilon ({epsilon_start} → {epsilon_min})"
)

plt.xlabel("Episode")
plt.ylabel("Average Reward")
plt.title("Fixed Epsilon vs Variable Epsilon")
plt.legend()
plt.grid(True)
plt.show()

# -------------------------------------------------
# Direct Numerical Comparison
# -------------------------------------------------

print("\n========== COMPARISON ==========")

print(f"Fixed Epsilon Average Reward:    {average_reward_fixed:.4f}")
print(f"Variable Epsilon Average Reward: {average_reward_variable:.4f}")

print(f"Fixed Epsilon Success Rate:      {success_rate_fixed:.2f}%")
print(f"Variable Epsilon Success Rate:   {success_rate_variable:.2f}%")

# -------------------------------------------------
# Close Environment
# -------------------------------------------------

env.close()


```
## Output:
```
NAME: PREM KUMAR S
REG NO: 212223240125
Number of states: 16
Number of actions: 4
Running Fixed Epsilon Monte Carlo Control...
Fixed epsilon experiment completed.
Final epsilon: 0.9
Running Variable Epsilon Monte Carlo Control...
Variable epsilon experiment completed.
Minimum epsilon: 0.05

Learned Policy - Fixed Epsilon
[['R' 'R' 'D' 'L']
 ['L' 'L' 'D' 'L']
 ['R' 'D' 'D' 'L']
 ['L' 'R' 'R' 'L']]

Estimated State-Value Function - Fixed Epsilon
[[0.182 0.208 0.239 0.153]
 [0.15  0.    0.329 0.   ]
 [0.164 0.286 0.735 0.   ]
 [0.    0.572 1.    0.   ]]

Learned Policy - Variable Epsilon
[['R' 'R' 'D' 'L']
 ['D' 'L' 'D' 'L']
 ['R' 'D' 'D' 'L']
 ['L' 'R' 'R' 'L']]

Estimated State-Value Function - Variable Epsilon
[[0.927 0.937 0.947 0.857]
 [0.818 0.    0.978 0.   ]
 [0.871 0.963 0.989 0.   ]
 [0.    0.989 1.    0.   ]]
NAME: PREMKUMAR S
REG NO: 212223240125

Final Q-table - Fixed Epsilon:
[[0.084 0.077 0.182 0.066]
 [0.122 0.    0.208 0.106]
 [0.092 0.239 0.138 0.218]
 [0.153 0.    0.    0.001]
 [0.15  0.11  0.    0.093]
 [0.    0.    0.    0.   ]
 [0.    0.329 0.    0.154]
 [0.    0.    0.    0.   ]
 [0.042 0.    0.164 0.007]
 [0.023 0.286 0.249 0.   ]
 [0.178 0.735 0.    0.056]
 [0.    0.    0.    0.   ]
 [0.    0.    0.    0.   ]
 [0.    0.194 0.572 0.195]
 [0.353 0.69  1.    0.238]
 [0.    0.    0.    0.   ]]

Final Q-table - Variable Epsilon:
[[0.676 0.759 0.927 0.694]
 [0.728 0.    0.937 0.724]
 [0.791 0.947 0.807 0.693]
 [0.857 0.    0.193 0.271]
 [0.484 0.818 0.    0.485]
 [0.    0.    0.    0.   ]
 [0.    0.978 0.    0.833]
 [0.    0.    0.    0.   ]
 [0.573 0.    0.871 0.624]
 [0.728 0.963 0.81  0.   ]
 [0.925 0.989 0.    0.923]
 [0.    0.    0.    0.   ]
 [0.    0.    0.    0.   ]
 [0.    0.89  0.989 0.774]
 [0.966 0.99  1.    0.936]
 [0.    0.    0.    0.   ]]
==============================================
             FINAL RESULTS
==============================================
NAME: PREMKUMAR S
REG NO: 212223240125
Fixed Epsilon (0.9):
  Average reward (last 1000): 0.0400
  Success rate (last 1000): 4.00%

Variable Epsilon:
  Epsilon range: 1.0 -> 0.05
  Average reward (last 1000): 0.9310
  Success rate (last 1000): 93.10%
```
<img width="1083" height="656" alt="image" src="https://github.com/user-attachments/assets/3d33cdca-25fc-4f45-9b86-da1f23c32c98" />

## Result:
```
The Monte Carlo Control algorithm was implemented on the FrozenLake-v1 environment using both Fixed Epsilon and Variable/Decaying Epsilon strategies.

For Fixed Epsilon (ε = 0.9):
- Average reward over the last 1000 episodes: 0.0330
- Success rate over the last 1000 episodes: 3.30%

For Variable Epsilon (ε = 1.0 → 0.05):
- Average reward over the last 1000 episodes: 0.9380
- Success rate over the last 1000 episodes: 93.80%

The learning curve shows that the Variable Epsilon strategy gradually improves during training and reaches an average reward of approximately 0.9 or higher, while the Fixed Epsilon strategy remains at a much lower reward level. The final Q-table and state-value function also show that the Variable Epsilon strategy learns significantly better state-action values.
```
## Inference:
```
The results demonstrate that Variable/Decaying Epsilon performs significantly better than Fixed Epsilon for Monte Carlo Control in the FrozenLake environment.

The Fixed Epsilon strategy maintains a high exploration level throughout training, which prevents the agent from sufficiently exploiting the learned optimal actions. This results in a low success rate of only 3.30%.

In contrast, the Variable Epsilon strategy starts with high exploration and gradually reduces epsilon from 1.0 to 0.05. This allows the agent to explore different actions during the early stages and increasingly exploit the learned policy during later stages.

Therefore, the Variable/Decaying Epsilon strategy provides a better balance between exploration and exploitation and achieves a much higher success rate of 93.80%. Hence, for this experiment, Variable Epsilon is more effective than Fixed Epsilon for learning an optimal policy using Monte Carlo Control.
```










