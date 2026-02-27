package vsmc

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
		idx := sampleU(c.ps, c.u)
		if idx != c.idx {
			t.Errorf("got %d, expected %d", idx, c.idx)
		}
	}
}

func TestResample(t *testing.T) {
	for _, c := range []struct {
		ps      []float64
		indices []int
		u       float64
	}{
		{[]float64{1.0}, []int{0}, 0.0},
		{[]float64{1.0}, []int{0}, 0.5},
		{[]float64{1.0}, []int{0}, 1.0},
		{[]float64{0.3, 0.5, 0.2}, []int{0, 1, 2}, 0.2},
		{[]float64{0.3, 0.5, 0.2}, []int{0, 1, 1}, 0.0},
		{[]float64{0.3, 0.5, 0.2}, []int{1, 2, 0}, 0.5},
		{[]float64{0.3, 0.5, 0.2}, []int{2, 1, 1}, 0.99},
	} {
		t.Logf("%+v", c)
		indices := make([]int, len(c.ps))
		resampleU(c.ps, indices, c.u)
		for i := range indices {
			if indices[i] != c.indices[i] {
				t.Errorf("got %v, expected %v", indices, c.indices)
			}
		}
	}
}
