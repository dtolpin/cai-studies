package vsmc

import (
	"bitbucket.org/dtolpin/gocai/simu"
	"bitbucket.org/dtolpin/gocai/vsmc/trace"
	"fmt"
	"maps"
	"math"
	"math/rand"
	"slices"
	"sync"
)

// Categorical sampling (for actions)
func Sample(ps []float64) int {
	return sampleU(ps, rand.Float64())
}

// Unit-testable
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
		if math.IsNaN(cum) {
			panic("cum is nan")
		}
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

// Guide is the policy guide. Given the state, the guide returns
// the action probability vector to sample an action at the given
// state.
type Guide interface {
	// Prior returns prior probabilities
	Prior(state []float64) (probs []float64)
	// Proposal returns probabilities of categorical proposal
	Proposal(state []float64) (probs []float64)
}

// Memoizer map keys

// (s, a) -> transition index (per particle)
type tCntKey[K comparable] struct {
	s K
	a int
}

// (s, a, ct) -> s' (for all particles)
type tMemKey[K comparable] struct {
	s  K
	a  int
	ct int
}

// SMC is encapsulation of sequential Monte Carlo sweep
type SMC[K comparable] struct {
	mdp    simu.MDP[K]
	guide  Guide
	nSteps int

	// Options
	MinESS float64 // ESS to resample

	// Ablation studies
	NoDeterministicPolicy bool
	NoSharedDynamics      bool
}

func NewSMC[K comparable](
	mdp simu.MDP[K],
	guide Guide,
	nSteps int,
) *SMC[K] {
	smc := &SMC[K]{
		mdp:    mdp,
		guide:  guide,
		nSteps: nSteps,
		MinESS: 0.5,
	}

	return smc
}

// SMC runs the simulator guided by the policy guide on a particle
// set. The trace of states, actions, and rewards is recorded and used
// elsewhere to learn the guide.
func (smc *SMC[K]) Sweep(
	particles [][]float64,
	temp float64,
	trace *trace.T,
) (logpy float64) {
	trace.Temp = temp
	nParticles := len(particles)

	// Memories
	// Policies
	pMem := make([]map[K]int, nParticles) // policy memories
	for ip := range nParticles {
		pMem[ip] = make(map[K]int)
	}

	// Transitions
	tCnt := make([]map[tCntKey[K]]int, nParticles) // transition counts
	for ip := range nParticles {
		tCnt[ip] = make(map[tCntKey[K]]int)
	}
	tMem := make(map[tMemKey[K]][]float64) // transition memory
	var tMemMtx sync.Mutex

	// Resampling aids
	plogws := make([]float64, nParticles)           // log weights
	pwghts := make([]float64, nParticles)           // weights
	pprobs := make([]float64, nParticles)           // probabilities
	pidxes := make([]int, nParticles)               // resampled indices
	particles_ := make([][]float64, nParticles)     // resampled particles
	pMem_ := make([]map[K]int, nParticles)          // resampled policy memories
	tCnt_ := make([]map[tCntKey[K]]int, nParticles) // resampled transition counts

	// sync channel, particles are advanced stepwise concurrently
	wait := make(chan bool, nParticles)

	for is := range smc.nSteps {
		for ip := range nParticles {
			go func() {
				state := particles[ip]
				trace.States[is][ip] = state
				skey := smc.mdp.SKey(state)

				var ok bool // memory hit, several times below

				// Choose an action for the current particle
				var (
					action                int
					priorLogprob, logprob float64
					proposed              bool
				)
				// Each particle's policy is deterministic.
				// If a particle visits the same state again,
				// the same action is taken unless
				// smc.NoDeterministicPolicy is true.
				if action, ok = pMem[ip][skey]; !ok ||
					smc.NoDeterministicPolicy {
					proposed = true
					prior := smc.guide.Prior(state)
					proposal := smc.guide.Proposal(state)
					action = Sample(proposal)
					priorLogprob = math.Log(prior[action])
					logprob = math.Log(proposal[action])
					pMem[ip][skey] = action
				} else {
					priorLogprob = 0.0
					logprob = 0.0
					proposed = false
				}
				trace.Proposed[is][ip] = proposed
				trace.Actions[is][ip] = action
				trace.PriorLogprob[is][ip] = priorLogprob

				// Transition to the next state with the same
				// stochastic choices in all particles: the ct'th
				// transition from the state through the action must
				// be the same in all particles.
				var (
					ct     int
					state_ []float64
				)
				tckey := tCntKey[K]{skey, action}
				if ct, ok = tCnt[ip][tckey]; !ok {
					ct = 0
					tCnt[ip][tckey] = ct
				}
				tCnt[ip][tckey] = ct + 1

				// Transition memory is shared among all particles
				// unless NoSharedDynamics is true.
				tmkey := tMemKey[K]{skey, action, ct}
				tMemMtx.Lock()
				if state_, ok = tMem[tmkey]; !ok ||
					smc.NoSharedDynamics {
					state_ = smc.mdp.Step(state, action)
					tMem[tmkey] = state_
				}
				tMemMtx.Unlock()

				// Compute particle weight
				reward := smc.mdp.Reward(state, action, state_)
				trace.Rewards[is][ip] = reward
				plogws[ip] += reward
				if proposed {
					plogws[ip] += temp * (priorLogprob - logprob)
					if math.IsNaN(plogws[ip]) {
						panic(fmt.Sprintf("plogws is nan: priorLogprob=%v logprob=%v, %v, %v", priorLogprob, logprob, smc.guide.Prior(particles[ip]), smc.guide.Proposal(particles[ip])))
					}
				}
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
		trace.Resampled[is] = resampled
		if resampled {
			// accumulate log evidence along the way
			logpy += maxlogw + math.Log(wsum) -
				math.Log(float64(nParticles))

			resample(pprobs, pidxes)
			for ip := range nParticles {
				particles_[ip] = particles[pidxes[ip]]
				pMem_[ip] = maps.Clone(pMem[pidxes[ip]])
				tCnt_[ip] = maps.Clone(tCnt[pidxes[ip]])
			}
			particles_, particles = particles, particles_
			pMem_, pMem = pMem, pMem_
			tCnt_, tCnt = tCnt, tCnt_
			for ip := range plogws {
				plogws[ip] = 0.0
			}
		}
	}

	return logpy
}
