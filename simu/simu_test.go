package simu

import (
	"testing"
)

func TestSample(t *testing.T) {
	for _, c := range []struct {
		ps  []float64
		u   float64
		idx int
	}{
		{[]float64{1.0}, 0.0, 0},
		{[]float64{1.0}, 0.5, 0},
		{[]float64{1.0}, 1.0, 0},
		{[]float64{0.3, 0.5, 0.2}, 0.6, 1},
		{[]float64{0.3, 0.5, 0.2}, 0.2, 0},
		{[]float64{0.3, 0.5, 0.2}, 0.9, 2},
	} {
		t.Logf("%+v", c)
		idx := SampleU(c.ps, c.u)
		if idx != c.idx {
			t.Errorf("got %d, expected %d", idx, c.idx)
		}
	}
}
