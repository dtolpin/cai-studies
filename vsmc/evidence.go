package vsmc

import (
	"bitbucket.org/dtolpin/gocai/simu"
	. "bitbucket.org/dtolpin/gocai/vsmc/model/ad"
	"bitbucket.org/dtolpin/infergo/ad"
)

type Evidence struct {
	states  [][][]float64
	actions [][]int
	rewards [][]float64
	guide   *simu.MLPGuide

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
	guide *simu.MLPGuide) *Evidence {

	xtz := make([]float64, guide.Nx()+guide.Nt()+guide.Nz())
	lte := LTE{actions, rewards}

	return &Evidence{
		states:  states,
		actions: actions,
		rewards: rewards,
		guide: guide,
		xtz:     xtz,
		lte:     lte,
	}
}

// TODO: parallelize Observe and Gradient

// The parameters are of the guide.
func (m *Evidence) Observe(θ []float64) float64 {
	
	m.θ = θ
	// guide buffers
	x, xt, tz, z :=
		m.xtz[:m.guide.Nx()], m.xtz[:m.guide.Nx()+m.guide.Nt()],
		m.xtz[m.guide.Nx():], m.xtz[m.guide.Nx()+m.guide.Nt():]

	var allogits []float64
	for is := range m.states {
		for ip := range m.states[is] {
			copy(x, m.states[is][ip])
			m.guide.Forward(θ, x, tz)
			allogits = append(allogits, z...)
			m.allxt = append(m.allxt, xt...)
		}
	}

	return m.lte.Observe(allogits)
}

func (m *Evidence) Gradient() []float64 {
	// guide buffers
	δxt := make([]float64, m.guide.Nx()+m.guide.Nt())
	δθ := make([]float64, m.guide.Nθ())

	// logit gradients
	δallogits := ad.Gradient()

	for is := range m.states {
		for range m.states[is] {
			xt := m.allxt[:m.guide.Nx()+m.guide.Nt()]
			m.allxt = m.allxt[len(xt):]

			δz := δallogits[:m.guide.Nz()]
			δallogits = δallogits[len(δz):]

			m.guide.Backward(m.θ, xt, δz, δxt, δθ)
		}
	}

	m.θ = nil

	if len(m.allxt) != 0 {
		panic("len(m.alxt) != 0")
	}
	if len(δallogits) != 0 {
		panic("len(δallogits) != 0")
	}

	return δθ
}
