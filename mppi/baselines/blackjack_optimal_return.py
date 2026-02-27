import random
from collections import defaultdict
from math import isclose

# ============================================================
# Card model (Sutton & Barto blackjack)
# ============================================================

CARD_VALUES = [1,2,3,4,5,6,7,8,9,10,10,10,10]
CARD_PROBS = [1/13]*13

def card_distribution():
    probs = defaultdict(float)
    for v,p in zip(CARD_VALUES, CARD_PROBS):
        probs[v] += p
    return list(probs.items())

CARD_DIST = card_distribution()   # [(value, prob), ...]

# ------------------------------------------------------------

def usable_ace(hand_sum, ace_count):
    return ace_count > 0 and hand_sum + 10 <= 21

def best_sum(hand_sum, ace_count):
    return hand_sum + 10 if usable_ace(hand_sum, ace_count) else hand_sum

# ============================================================
# Dealer outcome probabilities (cached DP)
# ============================================================

dealer_cache = {}

def dealer_outcomes(total, usable):
    """
    Returns distribution over final dealer outcomes:
    keys = 17..21 or 'bust'
    """
    key = (total, usable)
    if key in dealer_cache:
        return dealer_cache[key]

    results = defaultdict(float)

    # dealer sticks
    if total >= 17:
        results[total] = 1.0
        dealer_cache[key] = results
        return results

    # dealer hits
    for card, p in CARD_DIST:
        new_sum = total + card
        ace_count = 1 if usable else 0
        if card == 1:
            ace_count += 1

        usable_new = usable_ace(new_sum, ace_count)
        best = best_sum(new_sum, ace_count)

        if best > 21:
            results['bust'] += p
        else:
            sub = dealer_outcomes(best, usable_new)
            for k,v in sub.items():
                results[k] += p*v

    dealer_cache[key] = results
    return results

# ============================================================
# State space
# state = (player_sum, dealer_upcard, usable_ace)
# ============================================================

PLAYER_SUMS = range(12,22)
DEALER_SHOW = range(1,11)
USABLE = [False, True]

STATES = [(ps, d, u) for ps in PLAYER_SUMS
                        for d in DEALER_SHOW
                        for u in USABLE]

ACTIONS = ["hit", "stick"]

# ============================================================
# Value Iteration
# ============================================================

def expected_stick_value(player_sum, dealer_card):
    """Expected reward if player sticks."""
    outcomes = dealer_outcomes(dealer_card, dealer_card==1)
    value = 0.0

    for outcome, p in outcomes.items():
        if outcome == 'bust':
            value += p * 1
        else:
            if player_sum > outcome:
                value += p * 1
            elif player_sum < outcome:
                value += p * -1
            # draw gives 0
    return value


def hit_transitions(player_sum, usable):
    """Distribution over next states after hit."""
    transitions = []

    for card, p in CARD_DIST:
        new_sum = player_sum + card
        ace_count = 1 if usable else 0
        if card == 1:
            ace_count += 1

        usable_new = usable_ace(new_sum, ace_count)
        best = best_sum(new_sum, ace_count)

        if best > 21:
            transitions.append((None, p, -1))  # bust
        elif best < 12:
            # auto-hit region → keep drawing
            sub = hit_transitions(best, usable_new)
            for s2, p2, r in sub:
                transitions.append((s2, p*p2, r))
        else:
            transitions.append(((best, usable_new), p, 0))

    return transitions


def value_iteration():
    V = {s:0.0 for s in STATES}
    policy = {}

    while True:
        delta = 0

        for s in STATES:
            ps, dealer, usable = s

            # stick
            stick_v = expected_stick_value(ps, dealer)

            # hit
            hit_v = 0.0
            for (next_state, p, r) in hit_transitions(ps, usable):
                if next_state is None:
                    hit_v += p * r
                else:
                    next_ps, next_usable = next_state
                    hit_v += p * (r + V[(next_ps, dealer, next_usable)])

            best_v = max(hit_v, stick_v)
            delta = max(delta, abs(best_v - V[s]))
            V[s] = best_v
            policy[s] = "hit" if hit_v > stick_v else "stick"

        if delta < 1e-10:
            break

    return policy


# ============================================================
# Monte Carlo evaluation
# ============================================================

def draw_card():
    return random.choice(CARD_VALUES)

def play_episode(policy):
    player = [draw_card(), draw_card()]
    dealer = [draw_card(), draw_card()]

    def hand_value(hand):
        s = sum(hand)
        if 1 in hand and s+10 <= 21:
            return s+10, True
        return s, False

    while True:
        ps, usable = hand_value(player)
        if ps < 12:
            player.append(draw_card())
            continue

        action = policy[(ps, dealer[0], usable)]

        if action == "stick":
            break

        player.append(draw_card())
        ps,_ = hand_value(player)
        if ps > 21:
            return -1

    # dealer turn
    while True:
        ds,_ = hand_value(dealer)
        if ds >= 17:
            break
        dealer.append(draw_card())

    ps,_ = hand_value(player)
    ds,_ = hand_value(dealer)

    if ds > 21 or ps > ds:
        return 1
    if ps < ds:
        return -1
    return 0


def evaluate(policy, episodes=5_000_000):
    wins=losses=draws=0
    total=0

    for _ in range(episodes):
        r = play_episode(policy)
        total += r
        if r==1: wins+=1
        elif r==-1: losses+=1
        else: draws+=1

    print("\nMonte-Carlo evaluation")
    print("----------------------")
    print("episodes:", episodes)
    print("expected return:", total/episodes)
    print("win rate:", wins/episodes)
    print("loss rate:", losses/episodes)
    print("draw rate:", draws/episodes)


# ============================================================
# Run everything
# ============================================================

if __name__ == "__main__":
    print("Computing optimal policy via value iteration...")
    optimal_policy = value_iteration()

    print("Evaluating policy...")
    evaluate(optimal_policy, episodes=5_000_000)

