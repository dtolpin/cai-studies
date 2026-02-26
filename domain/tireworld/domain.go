package tireworld

import (
	"bitbucket.org/dtolpin/gocai/simu"
	"fmt"
	"math/rand"
	"slices"
)

const (
	rMove  = -0.1
	rGoal  = 10.0
	rStuck = -10.0
)

type T struct {
	nNodes   int
	nActions int

	roads    map[int][]int
	goal     int
	flatProb float64

	s0 []float64
}

func New(ins *Instance) *T {
	nNodes := len(ins.Nodes)
	nActions := nNodes
	roads := ins.Roads
	goal := ins.Goal
	flatProb := ins.FlatProb

	s0 := make([]float64, nNodes+2+nNodes)
	s0[ins.Start] = 1
	for _, i := range ins.Spares {
		s0[nNodes+2+i] = 1.0
	}

	if s0[nNodes+2+ins.Start] == 1.0 {
		// load the spare in the start node immediately
		s0[nNodes+2+ins.Start] = 0.0
		s0[nNodes+1] = 1.0
	}

	return &T{nNodes, nActions, roads, goal, flatProb, s0}
}

func (tw *T) S0() []float64 {
	return tw.s0
}

// Mask masks action to non-neihbors. It returns a vector
// with 1.0 for neighbor actions, 0.0 otherwise.
func (tw *T) Mask(state []float64) (mask []float64) {
	mask = make([]float64, tw.NActions())
	for i := range mask {
		mask[i] = 1e-10
	}
	node := tw.CurNode(state)
	neighbors := tw.roads[node]
	for _, n := range neighbors {
		mask[n] = 1.0
	}
	return mask
}

func (tw *T) CurNode(state []float64) int {
	node := 0
	for state[node] == 0.0 {
		node++
	}
	return node
}

func (tw *T) Neighbors(node int) []int {
	return tw.roads[node]
}

func (tw *T) Reward(
	state []float64, action int, state_ []float64,
) (r float64) {
	node := tw.CurNode(state)
	if node == tw.goal || state[tw.nNodes] == 1.0 {
		return r // absorbed
	}

	r += rMove
	node_ := tw.CurNode(state_)
	switch {
	case node_ == tw.goal:
		r += rGoal
	case state_[tw.nNodes] == 1.0: // has flat
		r += rStuck
	}
	return r
}

func (tw *T) Step(state []float64, action int) (state_ []float64) {
	node := tw.CurNode(state)
	if node == tw.goal || state[tw.nNodes] == 1.0 {
		return state // absorbed
	}

	neighbors := tw.roads[node]
	if !slices.Contains(neighbors, action) {
		fmt.Println(node, neighbors, action)
		return state // unrealisable action
	}

	state_ = make([]float64, len(state))
	copy(state_, state)
	if rand.Float64() < tw.flatProb {
		state_[tw.nNodes] = 1.0        // got flat
		if state[tw.nNodes+1] == 1.0 { // spare onboard
			// fix flat
			state_[tw.nNodes] = 0.0
			state_[tw.nNodes+1] = 0.0
		} else {
			return state_ // stuck
		}
	}

	// move to next node
	node_ := action
	state_[node] = 0.0
	state_[node_] = 1.0

	if state_[tw.nNodes+1] == 0 && // no spare onboard
		state_[tw.nNodes+2+node_] == 1.0 { // spare available
		// load spare
		state_[tw.nNodes+2+node_] = 0.0
		state_[tw.nNodes+1] = 1.0
	}

	return state_
}

type TSKey struct {
	node   int
	flat   bool
	spare  bool
	spares [2]int64
}

func (tw *T) SKey(state []float64) TSKey {
	node := tw.CurNode(state)
	flat := state[tw.nNodes] == 1.0
	spare := state[tw.nNodes+1] == 1.0
	spares := [2]int64{}
	iword := 0
	ibit := 0
	for i := range tw.nNodes {
		spares[iword] = spares[iword] * 2
		if state[tw.nNodes+2+i] == 1 {
			spares[iword] += 1.0
		}
		ibit++
		if ibit == 64 {
			iword++
			ibit = 0
		}
	}
	return TSKey{
		node,
		flat,
		spare,
		spares,
	}
}

func (tw *T) StateSize() int {
	return tw.nNodes + 2 + tw.nNodes
}

func (tw *T) NActions() int {
	return tw.nActions
}

// Ensure that T implements simu.MDP
var _ simu.MDP[TSKey] = &T{}
