package vsmc

import (
	. "bitbucket.org/dtolpin/gocai/vsmc/model/ad"
	"bitbucket.org/dtolpin/infergo/ad"
)

// MLPEvd with MLPGuide
type MLPEvd struct {
	states [][][]float64
	guide  *MLPGuide

	// need initialization
	xtz []float64
	lte LTE

	// do not need initialization
	θ               []float64
	allxt, allogits []float64
}

func NewMLPEvd(
	states [][][]float64,
	actions [][]int,
	rewards [][]float64,
	guide *MLPGuide) *MLPEvd {

	xtz := make([]float64, guide.Nx()+guide.Nt()+guide.Nz())
	lte := LTE{actions, rewards}

	return &MLPEvd{
		states: states,
		guide:  guide,
		xtz:    xtz,
		lte:    lte,
	}
}

// The parameters are of thm.
func (e *MLPEvd) Observe(θ []float64) float64 {

	e.θ = θ
	// model buffers
	xt := e.xtz[:e.guide.Nx()+e.guide.Nt()]

	var allogits []float64
	for is := range e.states {
		for ip := range e.states[is] {
			logits := e.guide.Logits(e.states[is][ip], e.xtz)
			allogits = append(allogits, logits...)
			e.allxt = append(e.allxt, xt...)
		}
	}

	return e.lte.Observe(allogits)
}

func (e *MLPEvd) Gradient() []float64 {
	// model buffers
	δxt := make([]float64, e.guide.Nx()+e.guide.Nt())
	δθ := make([]float64, e.guide.Nθ())

	// weight regularization N(0, 1)
	for i := range δθ {
		δθ[i] -= e.θ[i]
	}

	// logit gradients
	δallogits := ad.Gradient()

	for is := range e.states {
		for range e.states[is] {
			xt := e.allxt[:e.guide.Nx()+e.guide.Nt()]
			e.allxt = e.allxt[len(xt):]

			δz := δallogits[:e.guide.Nz()]
			δallogits = δallogits[len(δz):]

			e.guide.Backward(e.θ, xt, δz, δxt, δθ)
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
