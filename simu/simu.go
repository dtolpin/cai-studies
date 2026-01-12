package simu

// MDP is the interface of action Markov decision process simulator.
type MDP[K comparable] interface {
	// Reward returns the log of belief probability of being
	// in state state while performing action action.
	Reward(state []float64, action int, state_ []float64) float64
	// Step returns the next (stochastically drawn)
	// state after applying action action in state state.
	Step(state []float64, action int) (state_ []float64)
	// SKey returns bijective key for the state
	SKey(state []float64) K
	// S0 returns the initial state
	StateSize() int
	// NActions returns the number of actions
	NActions() int
}
