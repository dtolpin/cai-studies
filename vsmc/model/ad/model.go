package model

import (
	"bitbucket.org/dtolpin/infergo/ad"
	. "bitbucket.org/dtolpin/infergo/dist/ad"
	"math"
)

type Model struct {
	Actions [][]int
	Rewards [][]float64
}

func (m *Model) Observe(x []float64) float64 {
	if ad.Called() {
		ad.Enter()
	} else {
		ad.Setup(x)
	}
	var nSteps int

	nSteps = len(m.Actions)
	var nParticles int

	nParticles = len(m.Actions[0])
	var nActions int

	nActions = len(x) / (nSteps * nParticles)
	var logPy float64
	ad.Assignment(&logPy, ad.Arithmetic(ad.OpMul, ad.Arithmetic(ad.OpNeg, ad.Value(float64(nSteps))), ad.Elemental(math.Log, ad.Value(float64(nParticles)))))
	var logits []float64
	var logprobs []float64

	logprobs = make([]float64, nParticles)
	for t := range nSteps {
		for i := range nParticles {
			logits, x = x[:nActions], x[nActions:]
			var logZ float64
			ad.Assignment(&logZ, ad.Call(func(_ []float64) {
				D.LogSumExp(logits)
			}, 0))
			var logprob float64
			ad.Assignment(&logprob, ad.Arithmetic(ad.OpSub, &logits[m.Actions[t][i]], &logZ))
			ad.Assignment(&logprobs[i], ad.Arithmetic(ad.OpSub, ad.Arithmetic(ad.OpAdd, &m.Rewards[t][i], ad.Value(float64(logprob))), &logprob))

		}
		ad.Assignment(&logPy, ad.Arithmetic(ad.OpAdd, &logPy, ad.Call(func(_ []float64) {
			D.LogSumExp(logprobs)
		}, 0)))
	}

	return ad.Return(&logPy)
}
