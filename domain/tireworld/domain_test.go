package tireworld

import (
	"math"
	"math/rand"
	"slices"
	"testing"
)

func TestSKey(t *testing.T) {
	for _, c := range []struct {
		tw    *T
		state []float64
		skey  TSKey
	}{
		{
			&T{3, 2, map[int][]int{}, 0, 0.5, []float64{}},
			[]float64{1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0},
			TSKey{0, false, false, [2]int64{3, 0}},
		},
		{
			&T{3, 2, map[int][]int{}, 0, 0.5, []float64{}},
			[]float64{0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0},
			TSKey{1, true, false, [2]int64{2, 0}},
		},
	} {
		skey := c.tw.SKey(c.state)
		if skey != c.skey {
			t.Errorf("tw=%+v state=%v: expected skey=%v got=%v",
				*c.tw, c.state, c.skey, skey)
		}
	}
}

func testInstance(flatProb float64) *Instance {
	return &Instance{
		Nodes:    []string{"A", "B", "C"},
		Roads:    map[int][]int{0: {1}, 1: {2}},
		Spares:   []int{1},
		Start:    0,
		Goal:     2,
		FlatProb: flatProb,
		Horizon:  3,
	}
}

func TestStepInvalidActionNoChange(t *testing.T) {
	tw := New(testInstance(0))
	state := tw.S0()
	state_ := tw.Step(state, 2) // from node 0, only node 1 is reachable
	if !slices.Equal(state, state_) {
		t.Fatalf("invalid action must keep state unchanged, got %v -> %v", state, state_)
	}
}

func TestStepValidMoveLoadsSpare(t *testing.T) {
	tw := New(testInstance(0))
	state := tw.S0()
	state_ := tw.Step(state, 1)

	if state_[0] != 0 || state_[1] != 1 || state_[2] != 0 {
		t.Fatalf("expected move from node 0 to 1, got %v", state_[:3])
	}
	if state_[tw.nNodes+1] != 1 {
		t.Fatalf("expected spare onboard after reaching node with spare")
	}
	if state_[tw.nNodes+2+1] != 0 {
		t.Fatalf("expected spare at node 1 to be consumed into onboard slot")
	}
}

func TestStepFlatWithoutSpareGetsStuck(t *testing.T) {
	tw := New(testInstance(1)) // always flat
	state := tw.S0()
	state_ := tw.Step(state, 1)

	if state_[0] != 1 || state_[1] != 0 || state_[2] != 0 {
		t.Fatalf("expected no move when flat without spare, got nodes %v", state_[:3])
	}
	if state_[tw.nNodes] != 1 {
		t.Fatalf("expected flat flag to be set")
	}
}

func TestStepFlatWithOnboardSpareConsumesAndMoves(t *testing.T) {
	ins := &Instance{
		Nodes:    []string{"A", "B"},
		Roads:    map[int][]int{0: {1}},
		Spares:   nil,
		Start:    0,
		Goal:     1,
		FlatProb: 1,
		Horizon:  1,
	}
	tw := New(ins) // always flat
	state := tw.S0()
	state[tw.nNodes+1] = 1 // preload spare onboard
	state_ := tw.Step(state, 1)

	if state_[0] != 0 || state_[1] != 1 {
		t.Fatalf("expected move from node 0 to 1, got nodes %v", state_[:2])
	}
	if state_[tw.nNodes] != 0 {
		t.Fatalf("expected flat to be fixed using spare")
	}
	if state_[tw.nNodes+1] != 0 {
		t.Fatalf("expected onboard spare to be consumed")
	}
}

func TestRewardDeterministicCases(t *testing.T) {
	t.Run("goal move", func(t *testing.T) {
		ins := &Instance{
			Nodes:    []string{"A", "B"},
			Roads:    map[int][]int{0: {1}},
			Spares:   nil,
			Start:    0,
			Goal:     1,
			FlatProb: 0,
			Horizon:  1,
		}
		tw := New(ins)
		state := tw.S0()
		state_ := tw.Step(state, 1)
		r := tw.Reward(state, 1, state_)
		if math.Abs(r-9.9) > 1e-12 {
			t.Fatalf("expected 9.9, got %g", r)
		}
	})

	t.Run("flat stuck", func(t *testing.T) {
		ins := &Instance{
			Nodes:    []string{"A", "B"},
			Roads:    map[int][]int{0: {1}},
			Spares:   nil,
			Start:    0,
			Goal:     1,
			FlatProb: 1,
			Horizon:  1,
		}
		tw := New(ins)
		state := tw.S0()
		state_ := tw.Step(state, 1)
		r := tw.Reward(state, 1, state_)
		if math.Abs(r-(-10.1)) > 1e-12 {
			t.Fatalf("expected -10.1, got %g", r)
		}
	})
}

func TestMaskedProbsNormalizesNeighbors(t *testing.T) {
	tw := New(testInstance(0))
	state := tw.S0() // node 0, neighbors = [1]
	probs := []float64{0.2, 0.3, 0.5}
	masked := tw.MaskedProbs(state, probs)

	if masked[0] != 0 || masked[2] != 0 || masked[1] != 1 {
		t.Fatalf("expected only neighbor action probability to remain, got %v", masked)
	}
}

func TestMaskedProbsZeroMassOnNeighbors(t *testing.T) {
	tw := New(testInstance(0))
	state := tw.S0() // node 0, neighbors = [1]
	probs := []float64{1, 0, 0}
	masked := tw.MaskedProbs(state, probs)

	for i, p := range masked {
		if math.IsNaN(p) || math.IsInf(p, 0) {
			t.Fatalf("masked probs must be finite, got masked[%d]=%v (%v)", i, p, masked)
		}
	}
	sum := 0.0
	for _, p := range masked {
		sum += p
	}
	if math.Abs(sum-1) > 1e-12 {
		t.Fatalf("masked probs must sum to 1, got sum=%g (%v)", sum, masked)
	}
	if masked[0] != 0 || masked[2] != 0 {
		t.Fatalf("non-neighbor actions must remain zero, got %v", masked)
	}
}

func testKernelInstance(flatProb float64) *Instance {
	return &Instance{
		Nodes:    []string{"A", "B"},
		Roads:    map[int][]int{0: {1}},
		Spares:   nil,
		Start:    0,
		Goal:     1,
		FlatProb: flatProb,
		Horizon:  3,
	}
}

func TestStepKernelNoSpareMatchesFlatProb(t *testing.T) {
	p := 0.35
	tw := New(testKernelInstance(p))
	rand.Seed(1)

	n := 50000
	stuck := 0
	moved := 0
	for range n {
		state := slices.Clone(tw.S0())
		state_ := tw.Step(state, 1)
		if state_[tw.nNodes] == 1.0 {
			stuck++
		}
		if state_[1] == 1.0 {
			moved++
		}
	}

	stuckRate := float64(stuck) / float64(n)
	moveRate := float64(moved) / float64(n)
	wantStuck := p
	wantMove := 1 - p
	tol := 0.02 // comfortably above sampling error at n=50000
	if math.Abs(stuckRate-wantStuck) > tol {
		t.Fatalf("stuck rate=%g, want %g (tol=%g)", stuckRate, wantStuck, tol)
	}
	if math.Abs(moveRate-wantMove) > tol {
		t.Fatalf("move rate=%g, want %g (tol=%g)", moveRate, wantMove, tol)
	}
}

func TestStepKernelOnboardSpareConsumesWithFlatProb(t *testing.T) {
	p := 0.35
	tw := New(testKernelInstance(p))
	rand.Seed(2)

	n := 50000
	consumed := 0
	moved := 0
	for range n {
		state := slices.Clone(tw.S0())
		state[tw.nNodes+1] = 1.0 // onboard spare
		state_ := tw.Step(state, 1)
		if state_[1] == 1.0 {
			moved++
		}
		if state_[tw.nNodes+1] == 0.0 {
			consumed++
		}
	}

	consumeRate := float64(consumed) / float64(n)
	moveRate := float64(moved) / float64(n)
	tol := 0.02
	if math.Abs(consumeRate-p) > tol {
		t.Fatalf("spare-consume rate=%g, want %g (tol=%g)", consumeRate, p, tol)
	}
	if moveRate != 1.0 {
		t.Fatalf("expected always moving with onboard spare, got move rate=%g", moveRate)
	}
}

func expectedReturnTwoStepPath(flatProb float64) float64 {
	p := flatProb
	return p*(-10.1) + (1-p)*p*(-10.2) + (1-p)*(1-p)*9.8
}

func runFixedPathEpisode(tw *T, horizon int) float64 {
	state := slices.Clone(tw.S0())
	r := 0.0
	for range horizon {
		node := tw.curNode(state)
		action := 0
		if node == 0 {
			action = 1
		}
		if node == 1 {
			action = 2
		}
		state_ := tw.Step(state, action)
		r += tw.Reward(state, action, state_)
		state = state_
	}
	return r
}

func TestBaselineExpectedReturnSimplePath(t *testing.T) {
	ins := &Instance{
		Nodes:    []string{"A", "B", "C"},
		Roads:    map[int][]int{0: {1}, 1: {2}},
		Spares:   nil,
		Start:    0,
		Goal:     2,
		FlatProb: 0.4,
		Horizon:  4,
	}
	tw := New(ins)
	want := expectedReturnTwoStepPath(ins.FlatProb)
	rand.Seed(3)

	n := 100000
	got := 0.0
	for range n {
		got += runFixedPathEpisode(tw, ins.Horizon)
	}
	got /= float64(n)
	if math.Abs(got-want) > 0.06 {
		t.Fatalf("mean return=%g, want %g", got, want)
	}
}
