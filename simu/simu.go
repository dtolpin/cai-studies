package simu

import (
	"bitbucket.org/dtolpin/gomlp/mlp"
	"math"
	"math/rand"
	"slices"
)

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
type Guide interface {
	Probs(state []float64) (probs []float64)
}

// MLPGuide is an MLP-based guide, a common choice.
type MLPGuide struct {
	m *mlp.MLP
	Θ []float64
}

func NewMLPGuide(m *mlp.MLP) *MLPGuide {
	θ := make([] float64, m.Nθ())
	m.Init(θ)

	return &MLPGuide{m, θ}
}
	
func (g *MLPGuide) Probs(state []float64) (probs []float64) {
	xtz := make([]float64, g.m.Nx()+g.m.Nt()+g.m.Nz())
	x, tz, z := xtz[:g.m.Nx()], xtz[g.m.Nx():], xtz[g.m.Nx()+g.m.Nt():]

	copy(x, state)
	g.m.Forward(g.Θ, x, tz)

	// logits to probs
	zMax := slices.Max(z)
	probs = make([]float64, len(z))
	Z := 0.0
	for i := range z {
		probs[i] = math.Exp(z[i] - zMax)
		Z += probs[i]
	}
	for i := range probs {
		probs[i] /= Z
	}

	return probs
}

// Sample from categorical distribution returned by the guide
func Sample(ps []float64) int {
	return sampleU(ps, rand.Float64())
}

// unit-testable
func sampleU(ps []float64, u float64) int {
	cum := 0.0
	for i, p := range ps {
		cum += p
		if u < cum {
			return i
		}
	}

	return len(ps) - 1 // rounding error or bug
}
