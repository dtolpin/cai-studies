package advising

import (
	"bitbucket.org/dtolpin/gocai/simu"
	"math/rand"
)

const (
	probPassNoPrereq = 0.8
	probPass         = 0.2
)

const (
	costTakeCourse    = -1.0
	costRetakeCourse  = -2.0
	penaltyIncomplete = -5.0
)

type T struct {
	nCourses int
	actions  [][]int
	prereqs  [][]int
	requirs  []int
}

// makeActions builds the list of actions
func makeActions(nCourses, maxActions int) [][]int {
	kactions := [][]int{{}} // exactly k courses per action
	actions := kactions     // at most k courses per action
	for range maxActions {
		kactions_ := [][]int{}
		for _, action := range kactions {
		Courses:
			for ic := range nCourses {
				for _, jc := range action {
					if jc == ic {
						break Courses
					}
				}
				action_ := append(action, ic)
				kactions_ = append(kactions_, action_)
				actions = append(actions, action_)
			}
		}
		kactions = kactions_
	}

	return actions
}

func New(ins *Instance) *T {
	nCourses := len(ins.Courses)

	actions := makeActions(nCourses, ins.MaxNondefActions)
	prereqs := make([][]int, nCourses)
	for ic := range nCourses {
		prereqs[ic] = ins.Prerequisites[ic]
	}
	requirs := ins.Requirements

	return &T{
		nCourses,
		actions,
		prereqs,
		requirs,
	}
}

// isComplete returns True iff the academic program is complete
func(aa *T) isComplete(state []float64) bool {
	for _, ic := range aa.requirs {
		if state[2*ic + 1] == 0.0 {
			return false
		}
	}
	return true
}

func (aa *T) Reward(state []float64, action int, state_ []float64) float64 {
	r := 0.0
	if !aa.isComplete(state_) {
		r += penaltyIncomplete
	} else {
		return r
	}
	for _, ic := range aa.actions[action] {
		if state[2*ic + 1] == 0.0 {
			if state[2*ic] == 1.0 {
				r += costRetakeCourse
			} else {
				r += costTakeCourse
			}
		}
	}

	return r
}

func (aa *T) Step(state []float64, action int) []float64 {
	state_ := make([]float64, len(state))
	copy(state_, state)
	for _, ic := range aa.actions[action] {
		state_[2*ic] = 1.0
		var pPass float64
		if len(aa.prereqs[ic]) == 0 {
			pPass = probPassNoPrereq
		} else {
			pPass = probPass
			nPassed := 0
			for _, jc := range aa.prereqs[ic] {
				if state[2*jc+1] == 1.0 {
					nPassed++
				}
			}
			pPass += (1 - pPass) * float64(nPassed) /
				(float64(len(aa.prereqs[ic]) + 1))
		}
		if rand.Float64() < pPass {
			state_[2*ic+1] = 1.0
		}
	}
	return state_
}

func (aa *T) SKey(state []float64) int64 {
	k := int64(0)
	for _, b := range state {
		k = k*2 + int64(b)
	}

	return k
}

func (aa *T) StateSize() int {
	return 2 * aa.nCourses
}

func (aa *T) NActions() int {
	return len(aa.actions)
}

// Ensure that T implements simu.MDP
var (
	aa T
	_  simu.MDP[int64] = &aa
)
