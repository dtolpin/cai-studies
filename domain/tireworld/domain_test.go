package tireworld

import (
    "testing"
)

func TestSKey(t *testing.T) {
    for _, c := range []struct {
        tw *T
        state []float64 
        skey TSKey
    } {
        {
            &T{3, 2, map[int][]int{}, 0, 0.5, []float64{}},
            []float64{1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0},
            TSKey{ 0, false, false, [2]int64{3, 0}},
        },
        {
            &T{3, 2, map[int][]int{}, 0, 0.5, []float64{}},
            []float64{0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0},
            TSKey{1, true, false, [2]int64{2, 0}},
        },
    } {
        skey := c.tw.SKey(c.state)
        if skey != c.skey {
            t.Errorf("tw=%+v state=%v: expected skey=%v got=%v",
                    *c.tw, c.state, c.skey, skey)
        }
    }
}
