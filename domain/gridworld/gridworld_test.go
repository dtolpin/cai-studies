package gridworld

import (
	"testing"
)

func createGridWorlds() []*T {
	return []*T{
		New(5, 5,
		Landscape{
			Grass: {{1, 1}, {2, 2}, {3, 3}, {4, 4}},
			Paradise: {{4, 4}},
			Wall: {{2, 3}, {2, 4}, {3, 2}, {4, 2}},
		},
		1.0),
	}
}

func TestNew(t *testing.T) {
	createGridWorlds()
}

func TestSKey(t *testing.T) {
	for igw, gw := range createGridWorlds() {
		for _, state := range [][]float64 {
			{0, 0}, 
			{0, 3},
			{3, 3},
			{4, 2},
		} {
			k := gw.SKey(state)
			if state[0] != float64(k / len(gw.Grid)) ||
				state[1] != float64(k % len(gw.Grid[0])) {
					t.Errorf("world #%d: wrong key %d for state %v", 
						igw, k, state)
				}
		}
	}
}
