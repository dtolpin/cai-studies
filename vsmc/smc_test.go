package vsmc

import (
	"math"
	"slices"
	"testing"

	"bitbucket.org/dtolpin/gocai/vsmc/trace"
)

func TestSample(t *testing.T) {
	for _, c := range []struct {
		ps  []float64
		u   float64
		idx int
	}{
		{[]float64{1.0}, 0.0, 0},
		{[]float64{1.0}, 0.5, 0},
		{[]float64{1.0}, 1.0, 0},
		{[]float64{0.3, 0.5, 0.2}, 0.6, 1},
		{[]float64{0.3, 0.5, 0.2}, 0.2, 0},
		{[]float64{0.3, 0.5, 0.2}, 0.9, 2},
	} {
		t.Logf("%+v", c)
		idx := sampleU(c.ps, c.u)
		if idx != c.idx {
			t.Errorf("got %d, expected %d", idx, c.idx)
		}
	}
}

func TestResample(t *testing.T) {
	for _, c := range []struct {
		ps      []float64
		indices []int
		u       float64
	}{
		{[]float64{1.0}, []int{0}, 0.0},
		{[]float64{1.0}, []int{0}, 0.5},
		{[]float64{1.0}, []int{0}, 1.0},
		{[]float64{0.3, 0.5, 0.2}, []int{0, 1, 2}, 0.2},
		{[]float64{0.3, 0.5, 0.2}, []int{0, 1, 1}, 0.0},
		{[]float64{0.3, 0.5, 0.2}, []int{1, 2, 0}, 0.5},
		{[]float64{0.3, 0.5, 0.2}, []int{2, 1, 1}, 0.99},
	} {
		t.Logf("%+v", c)
		indices := make([]int, len(c.ps))
		resampleU(c.ps, indices, c.u)
		for i := range indices {
			if indices[i] != c.indices[i] {
				t.Errorf("got %v, expected %v", indices, c.indices)
			}
		}
	}
}

type fixedGuide struct {
	ps []float64
}

func (g fixedGuide) Probs(state []float64) []float64 {
	return g.ps
}

type loopMDP struct{}

func (m loopMDP) Reward(state []float64, action int, state_ []float64) float64 {
	return 0
}

func (m loopMDP) Step(state []float64, action int) []float64 {
	return []float64{0}
}

func (m loopMDP) SKey(state []float64) int {
	return int(state[0])
}

func (m loopMDP) StateSize() int {
	return 1
}

func (m loopMDP) NActions() int {
	return 2
}

type countedStepMDP struct {
	count int
}

func (m *countedStepMDP) Reward(state []float64, action int, state_ []float64) float64 {
	return 0
}

func (m *countedStepMDP) Step(state []float64, action int) []float64 {
	m.count++
	return []float64{float64(m.count)}
}

func (m *countedStepMDP) SKey(state []float64) int {
	return int(state[0])
}

func (m *countedStepMDP) StateSize() int {
	return 1
}

func (m *countedStepMDP) NActions() int {
	return 1
}

func TestSweepDeterministicPolicyMemoization(t *testing.T) {
	smc := NewSMC[int](loopMDP{}, fixedGuide{ps: []float64{1, 0}}, 2)
	particles := [][]float64{{0}}
	tr := trace.New(2, 1, 1)

	logpy := smc.Sweep(particles, 1.0, tr)

	if !tr.Proposed[0][0] {
		t.Fatalf("first visit must propose an action")
	}
	if tr.Proposed[1][0] {
		t.Fatalf("second visit to same state must reuse action")
	}
	if tr.Actions[0][0] != tr.Actions[1][0] {
		t.Fatalf("expected same memoized action, got %d then %d", tr.Actions[0][0], tr.Actions[1][0])
	}

	want := -math.Log(2)
	if math.Abs(logpy-want) > 1e-12 {
		t.Fatalf("logpy=%g, want %g", logpy, want)
	}
}

func TestSweepNoDeterministicPolicy(t *testing.T) {
	smc := NewSMC[int](loopMDP{}, fixedGuide{ps: []float64{1, 0}}, 2)
	smc.NoDeterministicPolicy = true
	particles := [][]float64{{0}}
	tr := trace.New(2, 1, 1)

	logpy := smc.Sweep(particles, 1.0, tr)

	if !tr.Proposed[0][0] || !tr.Proposed[1][0] {
		t.Fatalf("expected proposal on each visit when NoDeterministicPolicy is enabled")
	}

	want := -2 * math.Log(2)
	if math.Abs(logpy-want) > 1e-12 {
		t.Fatalf("logpy=%g, want %g", logpy, want)
	}
}

func TestSweepSharedDynamics(t *testing.T) {
	mdp := &countedStepMDP{}
	smc := NewSMC[int](mdp, fixedGuide{ps: []float64{1}}, 1)
	nParticles := 4
	particles := make([][]float64, nParticles)
	for i := range nParticles {
		particles[i] = []float64{0}
	}
	tr := trace.New(1, nParticles, 1)

	smc.Sweep(particles, 0.0, tr)

	for i := 1; i < nParticles; i++ {
		if particles[i][0] != particles[0][0] {
			t.Fatalf("expected shared dynamics to produce identical next states, got %v", particles)
		}
	}
}

func TestSweepNoSharedDynamics(t *testing.T) {
	mdp := &countedStepMDP{}
	smc := NewSMC[int](mdp, fixedGuide{ps: []float64{1}}, 1)
	smc.NoSharedDynamics = true
	nParticles := 4
	particles := make([][]float64, nParticles)
	for i := range nParticles {
		particles[i] = []float64{0}
	}
	tr := trace.New(1, nParticles, 1)

	smc.Sweep(particles, 0.0, tr)

	next := make([]float64, nParticles)
	for i := range nParticles {
		next[i] = particles[i][0]
	}
	slices.Sort(next)
	for i := 1; i < nParticles; i++ {
		if next[i] == next[i-1] {
			t.Fatalf("expected distinct next states without shared dynamics, got %v", particles)
		}
	}
}

type byStateGuide struct{}

func (g byStateGuide) Probs(state []float64) []float64 {
	if state[0] < 0.5 {
		return []float64{1, 0}
	}
	return []float64{0, 1}
}

type resamplePolicyMDP struct{}

func (m resamplePolicyMDP) Reward(state []float64, action int, state_ []float64) float64 {
	if action == 0 {
		return math.Inf(-1)
	}
	return 0
}

func (m resamplePolicyMDP) Step(state []float64, action int) []float64 {
	return []float64{1}
}

func (m resamplePolicyMDP) SKey(state []float64) int {
	return 0
}

func (m resamplePolicyMDP) StateSize() int {
	return 1
}

func (m resamplePolicyMDP) NActions() int {
	return 2
}

func TestSweepResampleCopiesPolicyMemory(t *testing.T) {
	smc := NewSMC[int](resamplePolicyMDP{}, byStateGuide{}, 2)
	smc.MinESS = 0.6
	particles := [][]float64{{0}, {1}}
	tr := trace.New(2, 2, 1)

	smc.Sweep(particles, 0.0, tr)

	if !tr.Resampled[0] {
		t.Fatalf("expected resampling after first step")
	}
	if tr.Actions[1][0] != 1 || tr.Actions[1][1] != 1 {
		t.Fatalf("expected both particles to inherit memoized action 1, got %v", tr.Actions[1])
	}
	if tr.Proposed[1][0] || tr.Proposed[1][1] {
		t.Fatalf("expected no proposal on second step due to memoized policy")
	}
}

type resampleTransitionMDP struct {
	a1Calls int
}

func (m *resampleTransitionMDP) Reward(state []float64, action int, state_ []float64) float64 {
	if action == 0 {
		return math.Inf(-1)
	}
	return 0
}

func (m *resampleTransitionMDP) Step(state []float64, action int) []float64 {
	if action == 0 {
		return []float64{0}
	}
	m.a1Calls++
	return []float64{10 + float64(m.a1Calls)}
}

func (m *resampleTransitionMDP) SKey(state []float64) int {
	return 0
}

func (m *resampleTransitionMDP) StateSize() int {
	return 1
}

func (m *resampleTransitionMDP) NActions() int {
	return 2
}

func TestSweepResampleCopiesTransitionCounts(t *testing.T) {
	mdp := &resampleTransitionMDP{}
	smc := NewSMC[int](mdp, byStateGuide{}, 2)
	smc.MinESS = 0.6
	smc.NoDeterministicPolicy = true
	particles := [][]float64{{0}, {1}}
	tr := trace.New(2, 2, 1)

	smc.Sweep(particles, 0.0, tr)

	if !tr.Resampled[0] {
		t.Fatalf("expected resampling after first step")
	}
	if particles[0][0] != 12 || particles[1][0] != 12 {
		t.Fatalf("expected both particles to use ct=1 transition and end at 12, got %v", particles)
	}
}
