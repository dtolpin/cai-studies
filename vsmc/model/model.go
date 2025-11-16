// Optimiziation model for Variational SMC
package model

import (
	. "bitbucket.org/dtolpin/infergo/dist"
	"math"
)

// L2E performs the second, 'reduce', step of evidence
// estimation. The parameters are logits of actions at each step
// for each particle.  The gradient of the model is intended to
// be plugged into backprop of MLP (bitbucket.org/dtolpin/gomlp)
// that outputs logits. L2E is put into a separated package to
// leverage automatic differentiation.
type L2E struct {
	Actions [][]int     // step, particle
	Rewards [][]float64 // step, particle
}

func (m *L2E) Observe(x []float64) float64 {
	nSteps := len(m.Actions)
	nParticles := len(m.Actions[0])
	nActions := len(x) / (nSteps * nParticles)

	logPy := -float64(nSteps) * math.Log(float64(nParticles))
	var logits []float64
	logprobs := make([]float64, nParticles)
	for t := range nSteps {
		for i := range nParticles {
			logits, x = x[:nActions], x[nActions:]
			logZ := D.LogSumExp(logits)
			logprob := logits[m.Actions[t][i]] - logZ
			logprobs[i] = m.Rewards[t][i] + float64(logprob) - logprob

		}
		logPy += D.LogSumExp(logprobs)
	}

	return logPy
}
