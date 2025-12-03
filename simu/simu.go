package simu

import (
	"math/rand"
)

// MDP is the interface of action Markov decision process simulator.
type MDP[K comparable] interface {
	// Reward returns the log of belief probability of being
	// in state state while performing action action.
	Reward(state []float64, action int, state_ []float64) float64
	// Step returns the next (stochastically drawn)
	// state after applying action action in state state.
	Step(state []float64, action int) (state_ []float64)
	// SKey returns action bijective key for the state
	SKey(state []float64) K

	StateSize() int
	NActions() int
}

// Guide is the policy guide. Given the state, the guide returns
// action probability vector to sample an action at the given
// state.
type Guide interface {
	Probs(state []float64) (probs []float64)
}

// Sample from categorical distribution returned by the guide
func Sample(ps []float64) int {
	return SampleU(ps, rand.Float64())
}

// Unit-testable, memoizable randomness
func SampleU(ps []float64, u float64) int {
	cum := 0.0
	for i, p := range ps {
		cum += p
		if u < cum {
			return i
		}
	}

	return len(ps) - 1 // rounding error or bug
}
