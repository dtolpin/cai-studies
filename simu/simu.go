package simu

// MDP is the interface of action Markov decision process simulator.
type MDP[K comparable] interface {
	// Reward returns the log of belief probability of being
	// in state state while performing action action.
	Reward(state []float64, action int) float64
	// Step returns the next (stochastically drawn)
	// state after applying action action in state state.
	Step(state []float64, action int) (state_ []float64)
	// SKey returns action bijective key for the state
	SKey(state []float64) K
}

// Guide is the policy guide. Given the state, the guide returns
// action probability vector to sample an action at the given
// state.
type Guide func(state []float64) []float64
