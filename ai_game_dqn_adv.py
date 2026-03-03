import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
from collections import deque

# ==========================
# Config
# ==========================
MAX_HP = 10
ACTIONS = ["attack", "defend"]

LR = 0.001
DISCOUNT = 0.95
BATCH_SIZE = 64
MEMORY_SIZE = 5000

EPSILON_START = 1.0
EPSILON_MIN = 0.05
EPSILON_DECAY = 0.995

TARGET_UPDATE_FREQ = 20
EPISODES = 500

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ==========================
# Neural Network
# ==========================
class DQN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, len(ACTIONS))
        )

    def forward(self, x):
        return self.net(x)


# ==========================
# Agent with Target Network
# ==========================
class DQNAgent:
    def __init__(self):
        self.model = DQN().to(DEVICE)
        self.target_model = DQN().to(DEVICE)
        self.target_model.load_state_dict(self.model.state_dict())

        self.optimizer = optim.Adam(self.model.parameters(), lr=LR)
        self.loss_fn = nn.MSELoss()

        self.memory = deque(maxlen=MEMORY_SIZE)
        self.epsilon = EPSILON_START

    def choose_action(self, state):
        if random.random() < self.epsilon:
            return random.randint(0, len(ACTIONS) - 1)

        state_tensor = torch.FloatTensor(state).to(DEVICE)
        with torch.no_grad():
            q_values = self.model(state_tensor)
        return torch.argmax(q_values).item()

    def store(self, experience):
        self.memory.append(experience)

    def train(self):
        if len(self.memory) < BATCH_SIZE:
            return

        batch = random.sample(self.memory, BATCH_SIZE)

        states, actions, rewards, next_states, dones = zip(*batch)

        states = torch.FloatTensor(states).to(DEVICE)
        next_states = torch.FloatTensor(next_states).to(DEVICE)
        actions = torch.LongTensor(actions).to(DEVICE)
        rewards = torch.FloatTensor(rewards).to(DEVICE)
        dones = torch.FloatTensor(dones).to(DEVICE)

        current_q = self.model(states).gather(1, actions.unsqueeze(1)).squeeze()
        next_q = self.target_model(next_states).max(1)[0]

        target_q = rewards + DISCOUNT * next_q * (1 - dones)

        loss = self.loss_fn(current_q, target_q.detach())

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

    def update_target(self):
        self.target_model.load_state_dict(self.model.state_dict())

    def decay_epsilon(self):
        if self.epsilon > EPSILON_MIN:
            self.epsilon *= EPSILON_DECAY
            self.epsilon = max(self.epsilon, EPSILON_MIN)


# ==========================
# Game Logic
# ==========================
def resolve_turn(player_action, ai_action):
    player_damage = 0
    ai_damage = 0

    if player_action == "attack":
        if ai_action == "attack":
            player_damage = 2
            ai_damage = 2
        elif ai_action == "defend":
            ai_damage = 1

    elif player_action == "defend":
        if ai_action == "attack":
            player_damage = 1

    return player_damage, ai_damage


def self_play_episode(agent):
    player_hp = MAX_HP
    ai_hp = MAX_HP
    total_reward = 0

    while player_hp > 0 and ai_hp > 0:
        state = np.array([ai_hp / MAX_HP, player_hp / MAX_HP])

        player_action = random.choice(ACTIONS)  # random opponent
        ai_action_index = agent.choose_action(state)
        ai_action = ACTIONS[ai_action_index]

        player_damage, ai_damage = resolve_turn(player_action, ai_action)

        player_hp -= player_damage
        ai_hp -= ai_damage

        next_state = np.array([
            max(ai_hp, 0) / MAX_HP,
            max(player_hp, 0) / MAX_HP
        ])

        done = player_hp <= 0 or ai_hp <= 0

        reward = 0
        if ai_hp <= 0:
            reward = -10
        elif player_hp <= 0:
            reward = 10
        else:
            reward = ai_damage - player_damage

        agent.store((state, ai_action_index, reward, next_state, done))
        agent.train()

        total_reward += reward

    return total_reward


# ==========================
# Training Loop
# ==========================
def train_agent():
    agent = DQNAgent()
    rewards = []

    for episode in range(EPISODES):
        reward = self_play_episode(agent)
        rewards.append(reward)

        agent.decay_epsilon()

        if episode % TARGET_UPDATE_FREQ == 0:
            agent.update_target()

        if episode % 50 == 0:
            print(f"Episode {episode}, Reward: {reward}, Epsilon: {agent.epsilon:.3f}")

    return agent, rewards


# ==========================
# Human Play
# ==========================
def play_human(agent):
    player_hp = MAX_HP
    ai_hp = MAX_HP

    while player_hp > 0 and ai_hp > 0:
        state = np.array([ai_hp / MAX_HP, player_hp / MAX_HP])

        print(f"\nYour HP: {player_hp} | AI HP: {ai_hp}")
        player_action = input("Choose action (attack/defend): ").strip().lower()

        if player_action not in ACTIONS:
            player_action = "attack"

        ai_action_index = agent.choose_action(state)
        ai_action = ACTIONS[ai_action_index]

        print(f"AI chose: {ai_action}")

        player_damage, ai_damage = resolve_turn(player_action, ai_action)

        player_hp -= player_damage
        ai_hp -= ai_damage

    if player_hp <= 0:
        print("\n🤖 AI Wins!")
    else:
        print("\n🎉 You Win!")


# ==========================
# Main
# ==========================
def main():
    print("Training AI...")
if torch.cuda.is_available():
   print(f"CUDA Available: {torch.cuda.is_available()}")
else:
   print(f"CPU Available: torch.__version__" )   
   
   agent, rewards = train_agent()
   print("Training complete. Showing graph...")
   plt.plot(rewards)
   plt.xlabel("Episode")
   plt.ylabel("Total Reward")
   plt.title("Training Reward Over Time")
   plt.show()
   agent.epsilon = 0  # no randomness during human play
   play_human(agent)


if __name__ == "__main__":
    main()