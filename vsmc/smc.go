package vsmc

import (
	"bitbucket.org/dtolpin/gocai/simu"
	_ "bitbucket.org/dtolpin/gocai/vsmc/model/ad"
	"math"
	"math/rand"
	"slices"
)

// Sample from categorical (for actions)
func sample(ps []float64) int {
	return sampleU(ps, rand.Float64())
}

// unit-testable
func sampleU(ps []float64, u float64) int {
	cum := 0.0
	for i, p := range ps {
		cum += p
		if u < cum {
			return i
		}
	}

	return len(ps) - 1 // rounding error or bug
}

// Systematic resampling (for particles)
func resample(ps []float64, indices []int) {
	resampleU(ps, indices, rand.Float64())
}

// unit-testable
func resampleU(ps []float64, indices []int, u float64) {
	step := 1 / float64(len(ps))
	for i, cum, n := -1, 0.0, 0; n != len(ps); {
		if u < cum {
			indices[n] = i
			n++
			u += step
		} else {
			i = (i + 1) % len(ps)
			cum += ps[i]
		}
	}
}

// Memoizer map keys

// (s, a) -> transition index (per particle)
type xCntKey[K comparable] struct {
	_ K
	_ int
}

// (s, a, ix) -> s' (for all particles)
type xMemKey[K comparable] struct {
	_ K
	_ int
	_ int
}

// SMC runs the simulator guided by the policy guide on a particle
// set. The log of states, actions, and rewards is recorded and used
// elsewhere to learn the guide.
func SMC[K comparable](
	// input
	mdp simu.MDP[K],
	guide simu.Guide,
	particles [][]float64,
	nSteps int,

	// output
	states [][][]float64,
	actions [][]int,
	rewards [][]float64,
) (logpy float64) {
	nParticles := len(particles)

	// Memories
	pMem := make([]map[K]int, nParticles) // policy memories
	for ip := range nParticles {
		pMem[ip] = make(map[K]int)
	}
	xCnt := make([]map[xCntKey[K]]int, nParticles) // transition counts
	for ip := range nParticles {
		xCnt[ip] = make(map[xCntKey[K]]int)
	}
	xMem := make(map[xMemKey[K]][]float64) // transition memory

	// log evidence, for monitoring
	logpy = 0.0

	// Resampling aids
	plogws := make([]float64, nParticles)
	pprobs := make([]float64, nParticles)
	pidxes := make([]int, nParticles)
	particles_ := make([][]float64, nParticles)

	for is := range nSteps {
		for ip := range nParticles {
			state := particles[ip]
			copy(states[is][ip], state)

			// Choose an action for the current
			// particle. Each particle's policy is
			// deterministic.
			aprobs := guide(state)
			skey := mdp.SKey(state)
			action, ok := pMem[ip][skey]
			if !ok {
				action = sample(aprobs)
				pMem[ip][skey] = action
			}
			actions[is][ip] = action

			// Compute particle weight.
			reward := mdp.Reward(state, action)
			rewards[is][ip] = reward
			logprob := math.Log(aprobs[action])
			plogws[ip] = reward - logprob

			// Transition to the next state with the same
			// stochastic choices in all particles: the
			// ix'th transition from state through action
			// must be the same in all particles.
			xckey := xCntKey[K]{skey, action}
			var ix int
			if ix, ok = xCnt[ip][xckey]; !ok {
				ix = 0
				xCnt[ip][xckey] = ix
			}
			xCnt[ip][xckey] = ix + 1

			xmkey := xMemKey[K]{skey, action, ix}
			var state_ []float64
			if state_, ok = xMem[xmkey]; !ok {
				state_ = mdp.Step(state, action)
				xMem[xmkey] = state_
			}
			copy(particles[ip], state_)
		}

		// Resample particles
		maxlogw := slices.Max(plogws)
		probsum := 0.0
		for ip := range nParticles {
			pprobs[ip] = math.Exp(plogws[ip] - maxlogw)
			probsum += pprobs[ip]
		}
		// accumulate log evidence along the way
		logpy += maxlogw + math.Log(probsum)
		for ip := range nParticles {
			pprobs[ip] /= probsum
		}
		resample(pprobs, pidxes)
		for ip := range nParticles {
			particles_[ip] = particles[pidxes[ip]]
		}
		particles_, particles = particles, particles_
	}

	return logpy
}
