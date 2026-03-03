import random
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np

# ==========================
# Config
# ==========================
MAX_HP = 10
ACTIONS = ["attack", "defend"]

LEARNING_RATE = 0.001
DISCOUNT = 0.95
EPSILON = 0.2

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ==========================
# Neural Network Model
# ==========================
class DQN(nn.Module):
    def __init__(self):
        super(DQN, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(2, 32),
            nn.ReLU(),
            nn.Linear(32, 32),
            nn.ReLU(),
            nn.Linear(32, len(ACTIONS))
        )

    def forward(self, x):
        return self.net(x)


# ==========================
# Agent
# ==========================
class DQNAgent:
    def __init__(self):
        self.model = DQN().to(DEVICE)
        self.optimizer = optim.Adam(self.model.parameters(), lr=LEARNING_RATE)
        self.loss_fn = nn.MSELoss()

    def choose_action(self, state):
        if random.random() < EPSILON:
            return random.randint(0, len(ACTIONS) - 1)

        state_tensor = torch.FloatTensor(state).to(DEVICE)
        with torch.no_grad():
            q_values = self.model(state_tensor)
        return torch.argmax(q_values).item()

    def train_step(self, state, action, reward, next_state, done):
        state_tensor = torch.FloatTensor(state).to(DEVICE)
        next_state_tensor = torch.FloatTensor(next_state).to(DEVICE)

        q_values = self.model(state_tensor)
        next_q_values = self.model(next_state_tensor)

        target = q_values.clone().detach()

        if done:
            target[action] = reward
        else:
            target[action] = reward + DISCOUNT * torch.max(next_q_values)

        loss = self.loss_fn(q_values, target)

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()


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


def play_round(agent):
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

        agent.train_step(state, ai_action_index, reward, next_state, done)

    if player_hp <= 0:
        print("\n🤖 AI Wins!")
    else:
        print("\n🎉 You Win!")


# ==========================
# Main
# ==========================
def main():
    agent = DQNAgent()

    while True:
        play_round(agent)
        again = input("\nPlay again? (y/n): ").strip().lower()
        if again != "y":
            break


if __name__ == "__main__":
    main()