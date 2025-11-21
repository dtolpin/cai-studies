// Optimiziation model for Variational SMC
package model

import (
	. "bitbucket.org/dtolpin/infergo/dist"
	"math"
)

// LTE performs the second, 'reduce', step of evidence
// estimation. The parameters are logits of actions at each step
// for each particle.  The gradient of the model is intended to
// be plugged into backprop of MLP (bitbucket.org/dtolpin/gomlp)
// that outputs logits. LTE is put into a separated package to
// leverage automatic differentiation.
type LTE struct {
	Actions [][]int     // step, particle
	Rewards [][]float64 // step, particle
}

func (m *LTE) Observe(allogits []float64) float64 {
	nSteps := len(m.Actions)
	nParticles := len(m.Actions[0])
	nActions := len(allogits) / (nSteps * nParticles)

	logpy := -float64(nSteps) * math.Log(float64(nParticles))
	var logits []float64
	logweights := make([]float64, nParticles)
	probs := make([]float64, nActions)
	for is := range nSteps {
		for ip := range nParticles {
			logits, allogits = allogits[:nActions], allogits[nActions:]
			logZ := D.LogSumExp(logits)
			logprob := logits[m.Actions[is][ip]] - logZ
			D.SoftMax(logits, probs)
			logweights[ip] = m.Rewards[is][ip] - logprob + float64(logprob)
		}
		logpy += D.LogSumExp(logweights)
	}

	return logpy
}
