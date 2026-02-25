package vsmc

import (
	"bitbucket.org/dtolpin/gomlp/mlp"
	"math"
	"slices"
)

// MLPGuide is an MLP-based guide.
type MLPGuide struct {
	*mlp.MLP
	Θ  []float64
	θ_ []float64
}

// Wraps an MLPGuide around an MLP
func NewMLPGuide(m *mlp.MLP) *MLPGuide {
	θ := make([]float64, m.Nθ())
	m.Init(θ)
	// We want to start optimization from a uniform guide.  For this,
	// we keep a copy of the initial parameters, and subtract the
	// output with the initial parameters from the output with the
	// current parameters in logits().
	θ_ := make([]float64, len(θ))
	copy(θ_, θ)

	return &MLPGuide{m, θ, θ_}
}

func (g *MLPGuide) logits(
	state []float64,
	xtz []float64,
) (logits []float64) {
	x, tz, z := xtz[:g.Nx()], xtz[g.Nx():], xtz[g.Nx()+g.Nt():]
	logits = make([]float64, g.Nz())

	copy(x, state)
	g.Forward(g.Θ, x, tz)
	copy(logits, z)
	// Subtract the output with the initial parameters
	// from the current output to learn logits relative
	// to the uniform guide.
	g.Forward(g.θ_, x, tz)
	for i := range logits {
		logits[i] -= z[i]
	}

	return logits
}

func (g *MLPGuide) Probs(state []float64) (probs []float64) {
	xtz := make([]float64, g.Nx()+g.Nt()+g.Nz())
	logits := g.logits(state, xtz)

	lMax := slices.Max(logits)
	probs = make([]float64, g.Nz())
	Z := 0.0
	for ia := range logits {
		probs[ia] = math.Exp(logits[ia] - lMax)
		Z += probs[ia]
	}
	for i := range probs {
		probs[i] /= Z
	}

	return probs
}

func (g *MLPGuide) Sample(state []float64, probs []float64) (
	action int,
) {
	return Sample(probs)
}
