package blackjack

import (
    "bitbucket.org/dtolpin/gocai/simu"
    "cmp"
    "math/rand"
)

// Actions
const (
    Hit = iota
    Stick
    nActions
)

const (
    stateSize = 4 // sum without ace, ace, dealer card, stuck
    cardNorm = 10.0
)

type T struct {
    Deck []float64
}

func New() *T {
    return &T{[]float64{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 10, 10}}
}

func (bj *T) drawCard(sum, ace float64) (float64, float64) {
    card := bj.Deck[rand.Intn(len(bj.Deck))]
    if card == 1 && ace == 0.0 { // ace
        ace = 1.0
    } else {
        sum += card / cardNorm
    }

    return sum, ace
}

func scoreHand(sum, ace float64) (score float64) {
    score = sum * cardNorm
    if ace == 1.0 {
        if score > 10 {
            score += 1.0
        } else {
            score += 11.0
        }
    }
    return score
}

// S0 samples an initial state
func (bj *T) S0() (state []float64) {
    state = make([]float64, stateSize)
    // player: draw two cards
    sum, ace := 0.0, 0.0
    for range 2 {
        sum, ace = bj.drawCard(sum, ace)
    }
    state[0] = sum
    state[1] = ace

    // dealer: draw one card and decide later whether ace is usable
    sum, ace = bj.drawCard(0, 0)
    state[2] = sum + ace

    return state
}

func (bj *T) Reward(
    state []float64,
    action int,
    state_ []float64,
) (r float64) {
    switch state[3] {
    case 0.0:   // playing
        if  scoreHand(state_[0], state_[1]) > 21 &&
            scoreHand(state[0], state[1]) <= 21 {
            r = -1
        }
    case 1.0:   // just stuck
        sum, ace := 0.0, 0.0
        if state_[2] == 1.0 {
            ace = 1.0
        } else {
            sum = state_[2]
        }
        score := 0.0
        for {
            sum, ace = bj.drawCard(sum, ace)
            score = scoreHand(sum, ace)
            if score >= 17 {
                break
            }
        }
        r = float64(
            cmp.Compare(scoreHand(state_[0], state_[1]),
            score))
    case 2.0:   // stuck earlier
    }

    return r
}

func (bj *T) Step(state []float64, action int) (state_ []float64) {
    switch state[3] {
    case 0.0:  // playing
        switch action {
        case Hit:
            state[0], state[1] = bj.drawCard(state[0], state[1])
        case Stick:
            state[3] = 1.0
        }
    case 1.0:  // stuck on the previous step
        state[3] = 2.0
    case 2.0:  // stuck earlier
    }

    return state_
}

func (bj *T) SKey(state []float64) (k int) {
    for _, s := range state {
        k = k * 31 + int(s * cardNorm)
    }
    return k
}

func (bj *T) NActions() int {
    return nActions
}

func (bj *T) StateSize() int {
    return stateSize
}

// Ensure that T implements simu.MDP
var _  simu.MDP[int] = &T{}
