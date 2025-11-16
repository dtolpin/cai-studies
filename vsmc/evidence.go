package vsmc

import (
	. "bitbucket.org/dtolpin/gocai/vsmc/model/ad"
)

type Evidence struct {
	l2e L2E
}

func (m *Evidence) Observe(x []float64) float64 {
	return 0
}

func (m *Evidence) Gradient() {
}
