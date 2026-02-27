package advising

import (
	"testing"
)

func TestMakeActions(t *testing.T) {
	for _, c := range []struct {
		nCourses, maxActions int
		nActions             int
	}{
		{1, 1, 1},
		{2, 1, 2},
		{3, 2, 6},
		{4, 3, 14},
		{4, 4, 15},
		{5, 2, 15},
	} {
		actions := makeActions(c.nCourses, c.maxActions)
		t.Log(actions)
		if len(actions) != c.nActions {
			t.Errorf("%+v: expected %d actions, got %d: %v",
				c, c.nActions, len(actions), actions)
		}
	}
}
