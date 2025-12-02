package trace

// Trace is the record of an SMC sweep.
type T struct {
	States    [][][]float64
	Proposed  [][]bool
	Actions   [][]int
	Rewards   [][]float64
	Resampled []bool
	Temp      float64
}

// NewTrace creates a Trace instance and allocates memory
// for the buffers.
func New(nSteps int, nParticles int, stateSize int) *T {
	t := T{}
	t.States = make([][][]float64, nSteps)
	t.Proposed = make([][]bool, nSteps)
	t.Actions = make([][]int, nSteps)
	t.Rewards = make([][]float64, nSteps)
	t.Resampled = make([]bool, nSteps)
	for is := range nSteps {
		t.States[is] = make([][]float64, nParticles)
		t.Proposed[is] = make([]bool, nParticles)
		t.Actions[is] = make([]int, nParticles)
		t.Rewards[is] = make([]float64, nParticles)
		for ip := range nParticles {
			t.States[is][ip] = make([]float64, stateSize)
		}
	}

	return &t
}
