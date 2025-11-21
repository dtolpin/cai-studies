package model

import (
	. "bitbucket.org/dtolpin/infergo/dist/ad"
	"bitbucket.org/dtolpin/infergo/ad"
	"math"
)

type LTE struct {
	Actions	[][]int
	Rewards	[][]float64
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
	ad.Assignment(&logpy, ad.Arithmetic(ad.OpMul, ad.Arithmetic(ad.OpNeg, ad.Value(float64(nSteps))), ad.Elemental(math.Log, ad.Value(float64(nParticles)))))
	var logits []float64
	var logweights []float64

	logweights = make([]float64, nParticles)
	var probs []float64

	probs = make([]float64, nActions)
	for is := range nSteps {
		for ip := range nParticles {
			logits, allogits = allogits[:nActions], allogits[nActions:]
			var logZ float64
			ad.Assignment(&logZ, ad.Call(func(_ []float64) {
				D.LogSumExp(logits)
			}, 0))
			var logprob float64
			ad.Assignment(&logprob, ad.Arithmetic(ad.OpSub, &logits[m.Actions[is][ip]], &logZ))
			ad.Call(func(_ []float64) {
				D.SoftMax(logits, probs)
			}, 0)
			ad.Assignment(&logweights[ip], ad.Arithmetic(ad.OpAdd, ad.Arithmetic(ad.OpSub, &m.Rewards[is][ip], &logprob), ad.Value(float64(logprob))))
		}
		ad.Assignment(&logpy, ad.Arithmetic(ad.OpAdd, &logpy, ad.Call(func(_ []float64) {
			D.LogSumExp(logweights)
		}, 0)))
	}

	return ad.Return(&logpy)
}
