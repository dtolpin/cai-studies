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
	// We want to start optimization from a neutral guide.
	θ := make([]float64, m.Nθ())
	m.Init(θ)
	θ_ := make([]float64, m.Nθ())
	copy(θ_, θ)

	return &MLPGuide{m, θ, θ_}
}

func (g *MLPGuide) Logits(
	state []float64,
	xtz []float64,
) (logits []float64) {
	x, tz, z := xtz[:g.Nx()], xtz[g.Nx():], xtz[g.Nx()+g.Nt():]
	logits = make([]float64, g.Nz())

	copy(x, state)
	g.Forward(g.Θ, x, tz)
	copy(logits, z)
	g.Forward(g.θ_, x, tz)
	for i := range logits {
		logits[i] -= z[i]
	}

	return logits
}

func (g *MLPGuide) Probs(state []float64) (probs []float64) {
	xtz := make([]float64, g.Nx()+g.Nt()+g.Nz())
	logits := g.Logits(state, xtz)

	lMax := slices.Max(logits)
	probs = make([]float64, g.Nz())
	Z := 0.0
	for i := range logits {
		probs[i] = math.Exp(logits[i] - lMax)
		Z += probs[i]
	}
	for i := range probs {
		probs[i] /= Z
	}

	return probs
}
