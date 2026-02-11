// Optimiziation model for Variational SMC
package model

import (
	"bitbucket.org/dtolpin/gocai/vsmc/trace"
	. "bitbucket.org/dtolpin/infergo/dist"
	"math"
)

// LtE (logits to evidence) performs the second, 'reduce', step
// of evidence estimation. The parameters are logits of actions
// at each step for each particle.  The gradient of the model is
// intended to be plugged into backprop of MLP
// (bitbucket.org/dtolpin/gomlp) that outputs logits. LtE is put
// into a separated package to leverage automatic
// differentiation.
type LtE trace.T // the data is the trace, so LtE is the

// Observe computes the surrogate objective function as
//
//	logq_t·nograd(\sum_t^T logpy_t) + logpy
//
// See https://arxiv.org/abs/1506.05254, Gradient Estimation
// Using Stochastic Computation Graphs by John Schulman, Nicolas
// Heess, Theophane Weber, Pieter Abbeel.
func (m *LtE) Observe(allogits []float64) float64 {
	nSteps := len(m.Actions)
	nParticles := len(m.Actions[0])
	nActions := len(allogits) / (nSteps * nParticles)
	priorLogprob := -math.Log(float64(nActions))

	var logits []float64
	logpys := make([]float64, nSteps)
	logqs := make([]float64, nSteps)
	logweights := make([]float64, nParticles)
	for is := range nSteps {
		for ip := range nParticles {
			logweights[ip] += m.Rewards[is][ip]
			logits, allogits = allogits[:nActions], allogits[nActions:]
			if m.Proposed[is][ip] {
                // An action is sampled only on the first
                // encounter of the state per particle;
                // otherwise, the previously sampled action is
                // reused.
                logZ := D.LogSumExp(logits)
				logprob := logits[m.Actions[is][ip]] - logZ
				logweights[ip] += m.Temp * (priorLogprob - logprob)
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

	// Surrogate objective logq·nograd(logpy) + logpy
	pd := 0.0 // path derivative
	sf := 0.0 // score function
	for is_ := range nSteps {
		is := nSteps - is_ - 1
		pd += logpys[is]
		sf += logqs[is] * float64(pd) // no gradient
	}

	return sf + pd
}
