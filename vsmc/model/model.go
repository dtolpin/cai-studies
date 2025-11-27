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
	Actions   [][]int     // step, particle
	Rewards   [][]float64 // step, particle
	Resampled []bool      // step
}

func (m *LTE) Observe(allogits []float64) float64 {
	nSteps := len(m.Actions)
	nParticles := len(m.Actions[0])
	nActions := len(allogits) / (nSteps * nParticles)

	logpy := 0.0
	var logits []float64
	logweights := make([]float64, nParticles)
	for is := range nSteps {
		for ip := range nParticles {
			logits, allogits = allogits[:nActions], allogits[nActions:]
			logZ := D.LogSumExp(logits)
			logprob := logits[m.Actions[is][ip]] - logZ
			logweights[ip] += m.Rewards[is][ip] -
				math.Log(float64(len(logits))) - logprob
		}
		if m.Resampled[is] {
			logpy += D.LogSumExp(logweights) -
				math.Log(float64(nParticles))
			for ip := range nParticles {
				logweights[ip] = 0.0
			}
		}
	}

	return logpy
}
