package vsmc

import (
	. "bitbucket.org/dtolpin/gocai/vsmc/model/ad"
	"bitbucket.org/dtolpin/gomlp/mlp"
	"bitbucket.org/dtolpin/infergo/ad"
)

type Evidence struct {
	states  [][][]float64
	actions [][]int
	rewards [][]float64
	m       *mlp.MLP

	// need initialization
	xtz []float64
	lte LTE

	// do not need initialization
	θ               []float64
	allxt, allogits []float64
}

func NewEvidence(
	states [][][]float64,
	actions [][]int,
	rewards [][]float64,
	m *mlp.MLP) *Evidence {

	xtz := make([]float64, m.Nx()+m.Nt()+m.Nz())
	lte := LTE{actions, rewards}

	return &Evidence{
		states:  states,
		actions: actions,
		rewards: rewards,
		m:       m,
		xtz:     xtz,
		lte:     lte,
	}
}

// TODO: parallelize Observe and Gradient

// The parameters are of thm.
func (e *Evidence) Observe(θ []float64) float64 {

	e.θ = θ
	// model buffers
	x, xt, tz, z :=
		e.xtz[:e.m.Nx()], e.xtz[:e.m.Nx()+e.m.Nt()],
		e.xtz[e.m.Nx():], e.xtz[e.m.Nx()+e.m.Nt():]

	var allogits []float64
	for is := range e.states {
		for ip := range e.states[is] {
			copy(x, e.states[is][ip])
			e.m.Forward(θ, x, tz)
			allogits = append(allogits, z...)
			e.allxt = append(e.allxt, xt...)
		}
	}

	return e.lte.Observe(allogits)
}

func (e *Evidence) Gradient() []float64 {
	// model buffers
	δxt := make([]float64, e.m.Nx()+e.m.Nt())
	δθ := make([]float64, e.m.Nθ())

	// Weight regularization
	for i := range δθ {
		δθ[i] -= e.θ[i]
	}

	// logit gradients
	δallogits := ad.Gradient()

	for is := range e.states {
		for range e.states[is] {
			xt := e.allxt[:e.m.Nx()+e.m.Nt()]
			e.allxt = e.allxt[len(xt):]

			δz := δallogits[:e.m.Nz()]
			δallogits = δallogits[len(δz):]

			e.m.Backward(e.θ, xt, δz, δxt, δθ)
		}
	}

	e.θ = nil

	if len(e.allxt) != 0 {
		panic("len(e.alxt) != 0")
	}
	if len(δallogits) != 0 {
		panic("len(δallogits) != 0")
	}

	return δθ
}
