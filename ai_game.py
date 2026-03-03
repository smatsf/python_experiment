import random
import numpy as np

# ==========================
# Game Config
# ==========================
MAX_HP = 10
ACTIONS = ["attack", "defend"]

LEARNING_RATE = 0.1
DISCOUNT = 0.9
EPSILON = 0.2  # exploration rate


# ==========================
# Q-Learning Agent
# ==========================
class QAgent:
    def __init__(self):
        # State = (ai_hp, player_hp)
        self.q_table = {}

    def get_q(self, state):
        if state not in self.q_table:
            self.q_table[state] = np.zeros(len(ACTIONS))
        return self.q_table[state]

    def choose_action(self, state):
        if random.random() < EPSILON:
            return random.randint(0, len(ACTIONS) - 1)
        return np.argmax(self.get_q(state))

    def update(self, state, action, reward, next_state):
        current_q = self.get_q(state)[action]
        max_future_q = np.max(self.get_q(next_state))
        new_q = current_q + LEARNING_RATE * (
            reward + DISCOUNT * max_future_q - current_q
        )
        self.q_table[state][action] = new_q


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
        state = (ai_hp, player_hp)

        print(f"\nYour HP: {player_hp} | AI HP: {ai_hp}")
        player_action = input("Choose action (attack/defend): ").strip().lower()

        if player_action not in ACTIONS:
            print("Invalid action. Defaulting to attack.")
            player_action = "attack"

        ai_action_index = agent.choose_action(state)
        ai_action = ACTIONS[ai_action_index]

        print(f"AI chose: {ai_action}")

        player_damage, ai_damage = resolve_turn(player_action, ai_action)

        player_hp -= player_damage
        ai_hp -= ai_damage

        next_state = (max(ai_hp, 0), max(player_hp, 0))

        # Reward logic
        reward = 0
        if ai_hp <= 0:
            reward = -10
        elif player_hp <= 0:
            reward = 10
        else:
            reward = ai_damage - player_damage

        agent.update(state, ai_action_index, reward, next_state)

    if player_hp <= 0:
        print("\n🤖 AI Wins!")
    else:
        print("\n🎉 You Win!")


# ==========================
# Main Loop
# ==========================
def main():
    agent = QAgent()

    while True:
        play_round(agent)
        again = input("\nPlay again? (y/n): ").strip().lower()
        if again != "y":
            break


if __name__ == "__main__":
    main()
