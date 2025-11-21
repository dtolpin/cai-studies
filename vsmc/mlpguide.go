package vsmc

import (
	"bitbucket.org/dtolpin/gomlp/mlp"
	"math"
	"slices"
)

// MLPGuide is an MLP-based guide.
type MLPGuide struct {
	*mlp.MLP
	Θ []float64
}

func NewMLPGuide(m *mlp.MLP) *MLPGuide {
	θ := make([]float64, m.Nθ())
	m.Init(θ)

	return &MLPGuide{m, θ}
}

func (g *MLPGuide) Probs(state []float64) (probs []float64) {
	xtz := make([]float64, g.Nx()+g.Nt()+g.Nz())
	x, tz, z := xtz[:g.Nx()], xtz[g.Nx():], xtz[g.Nx()+g.Nt():]

	copy(x, state)
	g.Forward(g.Θ, x, tz)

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
