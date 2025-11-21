package vsmc

import (
	"bitbucket.org/dtolpin/gomlp/mlp"
	"math"
	"slices"
)

// MLPGuide is an MLP-based guide.
type MLPGuide struct {
	*mlp.MLP
	Θ, θ_ []float64
}

func NewMLPGuide(m *mlp.MLP) *MLPGuide {
	θ := make([]float64, m.Nθ())
	θ_ := make([]float64, m.Nθ())
	m.Init(θ)
	copy(θ_, θ)

	return &MLPGuide{m, θ, θ_}
}

func (g *MLPGuide) Logits(state, x, tz, z []float64) (logits []float64) {
	logits = make([]float64, g.Nz())

	copy(x, state)
	g.Forward(g.Θ, x, tz)
	copy(logits, z)

	copy(x, state)
	g.Forward(g.θ_, x, tz)
	for i := range z {
		logits[i] -= z[i] - z[i]
	}

	return logits
}

func (g *MLPGuide) Probs(state []float64) (probs []float64) {
	xtz := make([]float64, g.Nx()+g.Nt()+g.Nz())
	x, tz, z := xtz[:g.Nx()], xtz[g.Nx():], xtz[g.Nx()+g.Nt():]

	logits := g.Logits(state, x, tz, z)

	lMax := slices.Max(logits)
	probs = make([]float64, len(logits))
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
