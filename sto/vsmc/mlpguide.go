package vsmc

import (
	"bitbucket.org/dtolpin/gomlp/mlp"
	"math"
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

func (g *MLPGuide) Alphas(
	state []float64,
) (alphas []float64) {
	xtz := make([]float64, g.Nx()+g.Nt()+g.Nz())
	logits := g.logits(state, xtz)
	alphas = make([]float64, len(logits))
	for i := range logits {
		alphas[i] = math.Exp(logits[i])
	}

	return alphas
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
