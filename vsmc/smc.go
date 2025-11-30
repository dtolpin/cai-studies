package vsmc

import (
	"bitbucket.org/dtolpin/gocai/simu"
	"math"
	"math/rand"
	"slices"
	"sync"
)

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
	s K
	a int
}

// (s, a, ix) -> s' (for all particles)
type xMemKey[K comparable] struct {
	s K
	a int
	i int
}

type SMC[K comparable] struct { // input
	mdp    simu.MDP[K]
	guide  simu.Guide
	nSteps int
	MAP    bool // When true, aligns the prior with the
	//             proposal
	// Options
	MinESS  float64 // ESS to resample
	StocPol bool    // Stochastic particle policies
}

func NewSMC[K comparable](
	mdp simu.MDP[K],
	guide simu.Guide,
	nSteps int,
	MAP bool,
) *SMC[K] {
	smc := &SMC[K]{
		mdp:     mdp,
		guide:   guide,
		nSteps:  nSteps,
		MAP:     MAP,
		MinESS:  1.,
		StocPol: false,
	}

	return smc
}

type Trace struct {
	states    [][][]float64
	proposed  [][]bool
	actions   [][]int
	rewards   [][]float64
	resampled []bool
}

func (smc *SMC[K]) NewTrace(nParticles int) *Trace {
	states := make([][][]float64, smc.nSteps)
	proposed := make([][]bool, smc.nSteps)
	actions := make([][]int, smc.nSteps)
	rewards := make([][]float64, smc.nSteps)
	resampled := make([]bool, smc.nSteps)
	for is := range smc.nSteps {
		states[is] = make([][]float64, nParticles)
		proposed[is] = make([]bool, nParticles)
		actions[is] = make([]int, nParticles)
		rewards[is] = make([]float64, nParticles)
		for ip := range nParticles {
			states[is][ip] = make([]float64, smc.mdp.StateSize())
		}
	}

	return &Trace{states, proposed, actions, rewards, resampled}
}

// SMC runs the simulator guided by the policy guide on a particle
// set. The trace of states, actions, and rewards is recorded and used
// elsewhere to learn the guide.
func (smc *SMC[K]) Sweep(particles [][]float64, trace *Trace) {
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
	// xMem is the only map shared between particles.
	var xMemMtx sync.Mutex

	// Resampling aids
	plogws := make([]float64, nParticles)       // log weights
	pwghts := make([]float64, nParticles)       // weights
	pprobs := make([]float64, nParticles)       // probabilities
	pidxes := make([]int, nParticles)           // resampled indices
	particles_ := make([][]float64, nParticles) // resampled particles

	// sync channel, particles are advanced stepwise oncurrently
	wait := make(chan bool, nParticles)

	for is := range smc.nSteps {
		for ip := range nParticles {
			go func() {
				state := particles[ip]
				copy(trace.states[is][ip], state)
				skey := smc.mdp.SKey(state)

				var ok bool // memory hit, several times below

				// Choose an action for the current particle
				var (
					action   int
					logprob  float64
					proposed bool
				)
				if smc.StocPol {
					proposed = true
					// Sample stochastic policies, as a
					// baseline. Because the size of the set of
					// stochastic policies is exponentially
					// larger than of deterministic policies,
					// this explores poorly.
					aprobs := smc.guide.Probs(state)
					action = simu.Sample(aprobs)
					logprob = math.Log(aprobs[action])
				} else {
					// Each partcile's policy is deterministic
					// during inference, which is the default
					// choice. Due to the Markovian property, a
					// stochastic policy is a combination of
					// deterministic policies, sampled at
					// each step, during playback.
					if action, ok = pMem[ip][skey]; !ok {
						proposed = true
						aprobs := smc.guide.Probs(state)
						action = simu.Sample(aprobs)
						logprob = math.Log(aprobs[action])
						pMem[ip][skey] = action
					} else {
						proposed = false
					}
				}
				trace.actions[is][ip] = action
				trace.proposed[is][ip] = proposed

				// Compute particle weight.
				reward := smc.mdp.Reward(state, action)
				trace.rewards[is][ip] = reward
				plogws[ip] += reward
				if proposed {
					var priorLogprob float64
					if smc.MAP {
						// Align the prior with proposal
						priorLogprob = logprob
					} else {
						// Keep the uniform prior
						priorLogprob =
							-math.Log(float64(smc.mdp.NActions()))
						plogws[ip] += priorLogprob - logprob
					}
				}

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

				// Transition memory is the only memory
				// shared among all particles, hence the mutex.
				xmkey := xMemKey[K]{skey, action, ix}
				var state_ []float64
				xMemMtx.Lock()
				if state_, ok = xMem[xmkey]; !ok {
					state_ = smc.mdp.Step(state, action)
					xMem[xmkey] = state_
				}
				xMemMtx.Unlock()
				particles[ip] = state_
				wait <- true
			}()
		}
		// Wait for all particles to finish the step
		for range nParticles {
			<-wait
		}

		// Update particle weights
		maxlogw := slices.Max(plogws)
		wsum := 0.0
		for ip := range nParticles {
			pwghts[ip] = math.Exp(plogws[ip] - maxlogw)
			wsum += pwghts[ip]
		}

		// Resample adaptively
		p2sum := 0.0
		for ip := range nParticles {
			pprobs[ip] = pwghts[ip] / wsum
			p2sum += pprobs[ip] * pprobs[ip]
		}
		ess := 1 / p2sum / float64(nParticles)
		resampled := ess < smc.MinESS || is == smc.nSteps-1
		trace.resampled[is] = resampled
		if resampled {
			resample(pprobs, pidxes)
			for ip := range nParticles {
				particles_[ip] = particles[pidxes[ip]]
			}
			particles_, particles = particles, particles_
			for ip := range plogws {
				plogws[ip] = 0.0
			}
		}
	}
}
