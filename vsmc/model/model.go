// Optimiziation model for Variational SMC
package model

import (
	. "bitbucket.org/dtolpin/infergo/dist"
	"math"
)

// LTE (logits to evidence) performs the second, 'reduce', step
// of evidence estimation. The parameters are logits of actions
// at each step for each particle.  The gradient of the model is
// intended to be plugged into backprop of MLP
// (bitbucket.org/dtolpin/gomlp) that outputs logits. LTE is put
// into a separated package to leverage automatic
// differentiation.
type LTE struct {
	Proposed  [][]bool
	Actions   [][]int     // step, particle
	Rewards   [][]float64 // step, particle
	Resampled []bool      // step
	MAP       bool        // when true, looks for the maximum
	//                       a posteriori policy by aligning
	//                       the prior with the proposal
}

// Observe computes the surrogate objective function
// in the form
//
//	logq(a_t|s_t)nograd(\sum_t^T logpy_t) + \sum_{t=1}^T logpy_t
//
// See https://arxiv.org/abs/1506.05254, Gradient Estimation
// Using Stochastic Computation Graphs by John Schulman, Nicolas
// Heess, Theophane Weber, Pieter Abbeel.
func (m *LTE) Observe(allogits []float64) float64 {
	nSteps := len(m.Actions)
	nParticles := len(m.Actions[0])
	nActions := len(allogits) / (nSteps * nParticles)

	var logits []float64
	logpys := make([]float64, nSteps)
	logqs := make([]float64, nSteps)
	logweights := make([]float64, nParticles)
	for is := range nSteps {
		for ip := range nParticles {
			logweights[ip] += m.Rewards[is][ip]
			logits, allogits = allogits[:nActions], allogits[nActions:]
			if m.Proposed[is][ip] {
				logZ := D.LogSumExp(logits)
				logprob := logits[m.Actions[is][ip]] - logZ
				var priorLogprob float64
				if m.MAP {
					// Align the prior with the proposal
					priorLogprob = float64(logprob)
				} else {
					// Keep the uniform prior
					priorLogprob = -math.Log(float64(len(logits)))
				}
				logweights[ip] += priorLogprob - logprob
				logqs[is] += logprob
			}
		}
		if m.Resampled[is] {
			logpys[is] = D.LogSumExp(logweights) -
				math.Log(float64(nParticles))
			for ip := range nParticles {
				logweights[ip] = 0.0
			}
		}
	}

	pd := 0.0 // path derivative
	sf := 0.0 // score function
	for is_ := range nSteps {
		is := nSteps - is_ - 1
		pd += logpys[is]
		sf += logqs[is] * float64(pd) // no gradient
	}

	return sf + pd
}
