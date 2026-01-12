package advising

import (
	"testing"
)

func TestMakeActions(t *testing.T) {
	for _, c := range []struct {
		nCourses, maxActions int
		nActions             int
	}{
		{1, 1, 2},
		{2, 1, 3},
		{3, 2, 7},
		{4, 3, 15},
		{4, 4, 16},
		{5, 2, 16},
	} {
		actions := makeActions(c.nCourses, c.maxActions)
		t.Log(actions)
		if len(actions) != c.nActions {
			t.Errorf("%+v: expected %d actions, got %d: %v",
				c, c.nActions, len(actions), actions)
		}
	}
}
