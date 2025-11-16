package vsmc

import (
	"bitbucket.org/dtolpin/gocai/simu"
	_ "bitbucket.org/dtolpin/gocai/vsmc/model/ad"
	"math"
	"math/rand"
	"slices"
	"sync"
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

// Memoizer map values
type pMemVal struct {
	action  int
	logprob float64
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
	pMem := make([]map[K]pMemVal, nParticles) // policy memories
	for ip := range nParticles {
		pMem[ip] = make(map[K]pMemVal)
	}
	xCnt := make([]map[xCntKey[K]]int, nParticles) // transition counts
	for ip := range nParticles {
		xCnt[ip] = make(map[xCntKey[K]]int)
	}
	xMem := make(map[xMemKey[K]][]float64) // transition memory
	// xMem is the only map shared between particles.
	var xMemMtx sync.Mutex

	// log evidence, for monitoring
	logpy = 0.0

	// Resampling aids
	plogws := make([]float64, nParticles)
	pprobs := make([]float64, nParticles)
	pidxes := make([]int, nParticles)
	particles_ := make([][]float64, nParticles)

	// sync channel
	wait := make(chan bool, nParticles)

	for is := range nSteps {
		for ip := range nParticles {
			go func() {
				state := particles[ip]
				copy(states[is][ip], state)
				skey := mdp.SKey(state)

				var ok bool // memory hit, several times below

				// Choose an action for the current particle. Each
				// particle's policy is deterministic.
				var alp pMemVal
				if alp, ok = pMem[ip][skey]; !ok {
					aprobs := guide(state)
					action := sample(aprobs)
					logprob := math.Log(aprobs[action])
					alp = pMemVal{action, logprob}
					pMem[ip][skey] = alp
				}
				action, logprob := alp.action, alp.logprob
				actions[is][ip] = action

				// Compute particle weight.
				reward := mdp.Reward(state, action)
				rewards[is][ip] = reward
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
				xMemMtx.Lock()
				if state_, ok = xMem[xmkey]; !ok {
					state_ = mdp.Step(state, action)
					xMem[xmkey] = state_
				}
				xMemMtx.Unlock()
				copy(particles[ip], state_)
				wait <- true
			}()
		}
		// Wait for all particles to finish the step
		for range nParticles {
			<-wait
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
