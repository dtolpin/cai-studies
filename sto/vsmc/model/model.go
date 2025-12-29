// Optimiziation model for Variational SMC
package model

import (
	"bitbucket.org/dtolpin/gocai/sto/vsmc/trace"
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
	nSteps := len(m.AProbs)
	nParticles := len(m.AProbs[0])
	nActions := len(allogits) / (nSteps * nParticles)
	uAlpha := make([]float64, nActions)
	for i := range uAlpha {
		uAlpha[i] = m.UAlpha
	}

	var logits []float64
	alpha := make([]float64, nActions)
	logpys := make([]float64, nSteps)
	logqs := make([]float64, nSteps)
	logweights := make([]float64, nParticles)
	for is := range nSteps {
		for ip := range nParticles {
			logweights[ip] += m.Rewards[is][ip]
			logits, allogits = allogits[:nActions], allogits[nActions:]
			if m.Proposed[is][ip] {
				// An action distribution is sampled only on the first
				// encounter of the state per particle; otherwise, the
				// previously sampled distribution is reused.
				for ia := range logits {
					alpha[ia] = math.Exp(logits[ia])
				}
				priorLogprob := Dir.Logp(uAlpha, m.AProbs[is][ip])
				logprob := Dir.Logp(alpha, m.AProbs[is][ip])
				logqs[is] += logprob
				logweights[ip] += m.Temp * (priorLogprob - logprob)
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
