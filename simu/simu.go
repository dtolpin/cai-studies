package simu

// MDP is the interface of a Markov decision process simulator.
type MDP[S comparable, A comparable] interface {
	// Factor returns the log of belief probability of being
	// in state s while performing action a.
	Factor(s S, a A) float64
	// Step returns the next (stochastically drawn)
	// state after applying action a in state s.
	Step(s S, a A) S
}

// Guide is a policy guide, a distribution over actions
// given state from which policies are drawn.
type Policy[S comparable] func(s S) []float64
