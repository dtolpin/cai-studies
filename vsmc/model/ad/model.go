package model

import (
	"bitbucket.org/dtolpin/infergo/ad"
	. "bitbucket.org/dtolpin/infergo/dist/ad"
	"math"
)

type LTE struct {
	Actions   [][]int
	Rewards   [][]float64
	Resampled []bool
}

func (m *LTE) Observe(allogits []float64) float64 {
	if ad.Called() {
		ad.Enter()
	} else {
		ad.Setup(allogits)
	}
	var nSteps int

	nSteps = len(m.Actions)
	var nParticles int

	nParticles = len(m.Actions[0])
	var nActions int

	nActions = len(allogits) / (nSteps * nParticles)
	var logpy float64
	ad.Assignment(&logpy, ad.Value(0.0))
	var logits []float64
	var logweights []float64

	logweights = make([]float64, nParticles)
	for is := range nSteps {
		for ip := range nParticles {
			logits, allogits = allogits[:nActions], allogits[nActions:]
			var logZ float64
			ad.Assignment(&logZ, ad.Call(func(_ []float64) {
				D.LogSumExp(logits)
			}, 0))
			var logprob float64
			ad.Assignment(&logprob, ad.Arithmetic(ad.OpSub, &logits[m.Actions[is][ip]], &logZ))
			ad.Assignment(&logweights[ip], ad.Arithmetic(ad.OpAdd, &logweights[ip], ad.Arithmetic(ad.OpSub, ad.Arithmetic(ad.OpSub, &m.Rewards[is][ip], ad.Elemental(math.Log, ad.Value(float64(len(logits))))), &logprob)))
		}
		if m.Resampled[is] {
			ad.Assignment(&logpy, ad.Arithmetic(ad.OpAdd, &logpy, ad.Arithmetic(ad.OpSub, ad.Call(func(_ []float64) {
				D.LogSumExp(logweights)
			}, 0), ad.Elemental(math.Log, ad.Value(float64(nParticles))))))
			for ip := range nParticles {
				ad.Assignment(&logweights[ip], ad.Value(0.0))
			}
		}
	}

	return ad.Return(&logpy)
}
