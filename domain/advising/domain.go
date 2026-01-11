package advising

import (
	"bitbucket.org/dtolpin/gocai/simu"
)

const (
	probPassNoPrereq  = 0.8
	probPass          = 0.2
	costTakeCourse    = -1
	costRetakeCourse  = -2
	penaltyIncomplete = -5
)

type T struct {
	nCourses  int
	actions   [][]int
	prereqs   [][]int
	requirs   []int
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

func (aa *T) Reward(state []float64, action int, state_ []float64) float64 {
	return 0.0
}

func (aa *T) Step(state []float64, action int) []float64 {
	return []float64{}
}

func (aa *T) SKey(state []float64) int64 {
	k := int64(0)
	for _, b := range state {
		k = k * 2 + int64(b)
	}

	return k
}

func (aa *T) StateSize() int {
	return 2*aa.nCourses
}

func (aa *T) NActions() int {
	return len(aa.actions)
}

// Ensure that T implements simu.mdp
var (
	aa T
	_ simu.MDP[int64] = &aa
)
