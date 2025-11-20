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
	Guide   simu.MLPGuide

	// need initialization
	xtz []float64
	lte LTE

	// do not need initialization
	θ               []float64
	allxt, allogits []float64
}

func makeEvidence(
	states [][][]float64,
	actions [][]int,
	rewards [][]float64,
	guide simu.MLPGuide) *Evidence {

	xtz := make([]float64, guide.Nx()+guide.Nt()+guide.Nz())
	lte := LTE{actions, rewards}

	return &Evidence{
		states:  states,
		actions: actions,
		rewards: rewards,
		xtz:     xtz,
		lte:     lte,
	}
}

// TODO: parallelize Observe and Gradient

// The parameters are of the guide.
func (m *Evidence) Observe(θ []float64) float64 {
	m.θ = θ
	// Guide buffers
	x, xt, tz, z :=
		m.xtz[:m.Guide.Nx()], m.xtz[:m.Guide.Nx()+m.Guide.Nt()],
		m.xtz[m.Guide.Nx():], m.xtz[m.Guide.Nx()+m.Guide.Nt():]

	for is := range m.states {
		for ip := range m.states[is] {
			copy(x, m.states[is][ip])
			m.Guide.Forward(θ, x, tz)
			m.allogits = append(m.allogits, z...)
			m.allxt = append(m.allxt, xt...)
		}
	}

	return m.lte.Observe(m.allogits)
}

func (m *Evidence) Gradient() []float64 {
	// Guide buffers
	δxt := make([]float64, m.Guide.Nx()+m.Guide.Nt())
	δθ := make([]float64, m.Guide.Nθ())

	// logit gradients
	δallogits := ad.Gradient()

	for is := range m.states {
		for range m.states[is] {
			xt := m.allxt[:m.Guide.Nx()+m.Guide.Nt()]
			m.allxt = m.allxt[len(xt):]

			δz := δallogits[:m.Guide.Nz()]
			δallogits = δallogits[len(δz):]

			m.Guide.Backward(m.θ, xt, δz, δxt, δθ)
		}
	}

	m.θ = nil

	if len(m.allogits) != 0 {
		panic("len(m.allogits) != 0")
	}
	if len(m.allxt) != 0 {
		panic("len(m.alxt) != 0")
	}

	return δθ
}
