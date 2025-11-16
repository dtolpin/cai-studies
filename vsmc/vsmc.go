package vsmc

import (
	"bitbucket.org/dtolpin/gocai/simu"
	_ "bitbucket.org/dtolpin/gocai/vsmc/model/ad"
	"math"
	"math/rand"
)

func sampleAction(actionProbs []float64) int {
	cum := 0.0
	u := rand.Float64()
	for action := range actionProbs {
		cum += actionProbs[action]
		if u < cum {
			return action
		}
	}

	return len(actionProbs) - 1
}

func resample(actionProbs []float64, indices []int) {
}

// SMC runs the simulator guided by the policy guide on a particle
// set. The log of states, actions, and reward is recorded and used
// elsewhere to learn the guide.
func SMC[K comparable](
	// input
	mdp simu.MDP[K],
	guide simu.Guide,
	particles [][]float64,
	Nsteps int,

	// output
	states [][][]float64,
	actions [][]int,
	rewards [][]float64,
) {
	nParticles := len(particles)
	particles_ := make([][]float64, nParticles)

	pMem := make([]map[K]int, nParticles) // policy memories
	for ip := range nParticles {
		pMem[ip] = make(map[K]int)
	}
	xCnt := make([]map[K]map[int]int, nParticles) // transition counts
	for ip := range nParticles {
		xCnt[ip] = make(map[K]map[int]int)
	}
	xMem := make(map[K]map[int]map[int][]float64) // transition memory

	logweights := make([]float64, nParticles)
	indices := make([]int, nParticles)
	for is := range Nsteps {
		for ip := range nParticles {
			state := particles[ip]
			copy(states[is][ip], state)

			// Deterministically choose an action for the current
			// particle.
			actionProbs := guide(state)
			skey := mdp.SKey(state)
			action, ok := pMem[ip][skey]
			if !ok {
				action = sampleAction(actionProbs)
				pMem[ip][skey] = action
			}
			actions[is][ip] = action

			// Compute particle weight.
			reward := mdp.Reward(state, action)
			rewards[is][ip] = reward
			logprob := math.Log(actionProbs[action])
			logweights[ip] = reward - logprob

			// Transition to the next state with the same
			// stochastic choices in all particles: the
			// ix'th transition from state through action
			// must be the same in all particles.
			if _, ok = xCnt[ip][skey]; !ok {
				xCnt[ip][skey] = make(map[int]int)
			}
			ix := 0
			if ix, ok = xCnt[ip][skey][action]; !ok {
				xCnt[ip][skey][action] = ix
			}
			xCnt[ip][skey][action] = ix + 1

			if _, ok = xMem[skey]; !ok {
				xMem[skey] = make(map[int]map[int][]float64)
			}
			if _, ok = xMem[skey][action]; !ok {
				xMem[skey][action] = make(map[int][]float64)
			}
			var state_ []float64
			if state_, ok = xMem[skey][action][ix]; !ok {
				state_ = mdp.Step(state, action)
				xMem[skey][action][ix] = state_
			}
			copy(particles[ip], state_)
		}

		// Resample particles
		// TODO: resample
		for ip := range nParticles {
			particles_[ip] = particles[indices[ip]]
		}
		particles, particles_ = particles_, particles
	}
}
