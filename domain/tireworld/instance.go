package tireworld

// Instance represents an instance of Triangle Tireworld domain
type Instance struct {
	Nodes    []string      `json:"NODES"`
	Roads    map[int][]int `json:"ROADS"`
	Spares   []int         `json:"SPARES"`
	Start    int           `json:"START"`
	Goal     int           `json:"GOAL"`
	FlatProb float64       `json:"FLAT_PROB"`
	Horizon  int           `json:"horizon"`
}
