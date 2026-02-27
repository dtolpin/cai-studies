package gridworld

import (
	"encoding/json"
	"testing"
)

func createGridWorlds() []*T {
	return []*T{
		New(3, 6,
			Landscape{
				Meadow: {{1, 1}, {2, 3}, {2, 4}},
				Goal:   {{2, 5}},
				Wall:   {{0, 4}, {1, 4}},
			},
			0.8,
			1.0),
		New(5, 5,
			Landscape{
				Meadow: {{1, 1}, {2, 2}, {3, 3}},
				Goal:   {{4, 4}},
				Wall:   {{2, 3}, {2, 4}, {3, 2}, {4, 2}},
			},
			1.0,
			0.1),
	}
}

func TestNew(t *testing.T) {
	createGridWorlds()
}

func TestSKey(t *testing.T) {
	for igw, gw := range createGridWorlds() {
		for _, c := range []struct {
			i, j int
		}{
			{0, 0},
			{0, 3},
			{3, 3},
			{4, 2},
		} {
			state := gw.LocToState(c.i, c.j)
			k := gw.SKey(state)
			i, j := gw.StateToLoc(state)
			if i != k/len(gw.Grid[0]) || j != k%len(gw.Grid[0]) {
				t.Errorf("world #%d: wrong key %d for state %v",
					igw, k, state)
			}
		}
	}
}

func TestJSON(t *testing.T) {
	for igw, gw := range createGridWorlds() {
		encoded, err := json.Marshal(gw)
		if err != nil {
			t.Errorf("world #%d: cannot encode as json: %v", igw, err)
		}
		t.Logf("world #%d as JSON: %s", igw, string(encoded))

		var gw_ = &T{}
		err = json.Unmarshal(encoded, gw_)
		if err != nil {
			t.Errorf("world #%d: cannot decode json :%v", igw, err)
		}

		if gw.PSucc != gw_.PSucc {
			t.Errorf("world #%d: altered through json", igw)
		}
		for i := range gw.Grid {
			for j := range gw.Grid[0] {
				if gw.Grid[i][j] != gw_.Grid[i][j] {
					t.Errorf("world #%d: altered through json", igw)
				}
			}
		}
	}
}
