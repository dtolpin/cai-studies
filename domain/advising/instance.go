package advising

// Instance represents an instance of Academic Advising domain
type Instance struct {
	Courses          []string      `json:"COURSES"`
	Prerequisites    map[int][]int `json:"PREREQUISITES"`
	Requirements     []int         `json:"PROGRAM_REQUIREMENTS"`
	MaxNondefActions int           `json:"max-nondef-actions"`
	Horizon          int           `json:"max-horizon"`
}
