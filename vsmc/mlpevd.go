package vsmc

import (
	. "bitbucket.org/dtolpin/gocai/vsmc/model/ad"
	"bitbucket.org/dtolpin/gocai/vsmc/trace"
	"bitbucket.org/dtolpin/infergo/ad"
	"math"
)

// Evidence with MLPGuide
type MLPEvd struct {
	trace *trace.T
	guide *MLPGuide
	mask  func(state []float64) []float64

	xtz      []float64 // needs initialization
	θ, allxt []float64 // do not need initialization
}

func NewMLPEvd(trace *trace.T, guide *MLPGuide) *MLPEvd {
	return &MLPEvd{
		trace: trace,
		guide: guide,
		xtz:   make([]float64, guide.Nx()+guide.Nt()+guide.Nz()),
	}
}

func NewMaskedMLPEvd(
	trace *trace.T,
	guide *MLPGuide,
	mask func(state []float64) []float64,
) (e *MLPEvd) {
	e = NewMLPEvd(trace, guide)
	e.mask = mask
	return e
}

func (e *MLPEvd) Observe(θ []float64) float64 {
	e.θ = θ
	xt := e.xtz[:e.guide.Nx()+e.guide.Nt()]

	var allogits []float64
	for _, step := range e.trace.States {
		for _, state := range step {
			logits := e.guide.logits(state, e.xtz)
			if e.mask != nil {
				mMax := 0.0
				for ia, m := range e.mask(state) {
					logits[ia] += math.Log(m)
					if m > mMax {
						mMax = m
					}
				}
				if mMax == 0 {
					for ia := range logits {
						logits[ia] = 0.0
					}
				}
			}
			allogits = append(allogits, logits...)
			e.allxt = append(e.allxt, xt...)
		}
	}

	return ((*LtE)(e.trace)).Observe(allogits)
}

func (e *MLPEvd) Gradient() []float64 {
	// model buffers
	δxt := make([]float64, e.guide.Nx()+e.guide.Nt())
	δθ := make([]float64, e.guide.Nθ())

	// weight regularization N(0, 1)
	if false {
		for i := range δθ {
			δθ[i] -= e.θ[i]
		}
	}

	// logit gradients
	δallogits := ad.Gradient()

	lenXt := e.guide.Nx() + e.guide.Nt()
	lenZ := e.guide.Nz()
	for is := range e.trace.States {
		for range e.trace.States[is] {
			xt := e.allxt[:lenXt]
			e.allxt = e.allxt[lenXt:]

			δz := δallogits[:lenZ]
			δallogits = δallogits[lenZ:]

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
