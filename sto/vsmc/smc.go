package vsmc

import (
	"bitbucket.org/dtolpin/gocai/simu"
	"bitbucket.org/dtolpin/gocai/sto/vsmc/trace"
	"gonum.org/v1/gonum/stat/distmv"
	"math"
	"math/rand"
	"slices"
	"sync"
)

// Categorical sampling (for actions)
func sample(ps []float64) int {
	return sampleU(ps, rand.Float64())
}

// Unit-testable, memoizable randomness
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

// Guide is the policy guide. Given the state, the guide returns
// the Dirichlet concentration vector to sample action probabilities
// at the given state.
type Guide interface {
	// Alphas returns concentrations of Dirichlet proposal
	Alphas(state []float64) (alphas []float64)
}

// Memoizer map keys
type auMemKey[K comparable] struct {
	s  K
	cs int
}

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
	MinESS  float64 // ESS to resample
	Mixture bool    // posterior over mixtures of policies
}

func NewSMC[K comparable](
	mdp simu.MDP[K],
	guide Guide,
	nSteps int,
) *SMC[K] {
	smc := &SMC[K]{
		mdp:     mdp,
		guide:   guide,
		nSteps:  nSteps,
		MinESS:  1.,
		Mixture: false,
	}

	return smc
}

// SMC runs the simulator guided by the policy guide on a particle
// set. The trace of states, actions, and rewards is recorded and used
// elsewhere to learn the guide.
func (smc *SMC[K]) Sweep(
	particles [][]float64,
	temp float64,
	ualpha float64,
	trace *trace.T,
) (logpy float64) {
	trace.Temp = temp
	trace.UAlpha = ualpha
	nParticles := len(particles)

	// Probability of drawing a policy from uniform dirichlet
	// over action probs simplex
	uAlpha := make([]float64, smc.mdp.NActions())
	for i := range uAlpha {
		uAlpha[i] = ualpha
	}
	udir := distmv.NewDirichlet(uAlpha, nil)
	priorLogprob := udir.LogProb(udir.Rand(nil))

	// Memories
	// Policies
	pMem := make([]map[K][]float64, nParticles) // policy memories
	for ip := range nParticles {
		pMem[ip] = make(map[K][]float64)
	}
	auCnt := make([]map[K]int, nParticles) // state visit counts
	for ip := range nParticles {
		auCnt[ip] = make(map[K]int)
	}
	auMem := // action selection memory
		make(map[auMemKey[K]]float64, nParticles)
	var auMemMtx sync.Mutex

	// Transitions
	tCnt := make([]map[tCntKey[K]]int, nParticles) // transition counts
	for ip := range nParticles {
		tCnt[ip] = make(map[tCntKey[K]]int)
	}
	tMem := make(map[tMemKey[K]][]float64) // transition memory
	var tMemMtx sync.Mutex

	// Resampling aids
	plogws := make([]float64, nParticles)       // log weights
	pwghts := make([]float64, nParticles)       // weights
	pprobs := make([]float64, nParticles)       // probabilities
	pidxes := make([]int, nParticles)           // resampled indices
	particles_ := make([][]float64, nParticles) // resampled particles

	// sync channel, particles are advanced stepwise concurrently
	wait := make(chan bool, nParticles)

	for is := range smc.nSteps {
		for ip := range nParticles {
			go func() {
				state := particles[ip]
				trace.States[is][ip] = state
				skey := smc.mdp.SKey(state)

				var ok bool // memory hit, several times below

				// Choose an action distribution for the current
				// particle
				var (
					aprobs   []float64
					logprob  float64
					proposed bool
				)
				// Each particle's stochastic policy is fixed.
				// If a particle visits the same state again,
				// the action probabilities are reused rather
				// than sampled. However, if smc.Mixture is true,
				// the posterior over mixtures of stochastic policies
				// is inferred.
				if aprobs, ok = pMem[ip][skey]; !ok || smc.Mixture {
					proposed = true
					alphas := smc.guide.Alphas(state)
					d := distmv.NewDirichlet(alphas, nil)
					aprobs = d.Rand(nil)
					logprob = d.LogProb(aprobs)
					pMem[ip][skey] = aprobs
				} else {
					proposed = false
				}
				trace.Proposed[is][ip] = proposed
				trace.AProbs[is][ip] = aprobs

				// Action selection with the same stochastic choices
				// in all particles: the choice on the cs'th
				// visit of the state must depend on the same
				// random choice in all particles.
				var (
					action int
					cs     int
					au     float64
				)
				if cs, ok := auCnt[ip][skey]; !ok {
					cs = 0
					auCnt[ip][skey] = cs
				}
				auCnt[ip][skey] = cs + 1

				// Action randomness is shared among all particles.
				aukey := auMemKey[K]{skey, cs}
				auMemMtx.Lock()
				if au, ok = auMem[aukey]; !ok {
					au = rand.Float64()
					auMem[aukey] = au
				}
				auMemMtx.Unlock()
				action = sampleU(aprobs, au)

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

				// Transition memory is shared among all particles.
				tmkey := tMemKey[K]{skey, action, ct}
				tMemMtx.Lock()
				if state_, ok = tMem[tmkey]; !ok {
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
			}
			particles_, particles = particles, particles_
			for ip := range plogws {
				plogws[ip] = 0.0
			}
		}
	}

	return logpy
}
