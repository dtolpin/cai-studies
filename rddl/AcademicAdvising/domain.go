package main

import (
	"encoding/json"
	"fmt"
	"math/rand"
	"os"
)

// CourseStatus tracks whether a course has been taken and passed
type CourseStatus struct {
	Taken  bool
	Passed bool
}

// AcademicAdvisingMDP represents the academic advising domain
type AcademicAdvisingMDP struct {
	// Domain-level parameters (shared by all courses)
	PriorProbPassNoPrereq  float64
	PriorProbPass          float64
	CourseCost             float64
	CourseRetakeCost       float64
	ProgramIncompletePenalty float64
	
	// Course configuration
	CourseNames          []string
	Prerequisites        [][]bool // Prerequisites[i][j] = true if course i is prereq of course j
	ProgramRequirements  []bool   // ProgramRequirements[i] = true if course i is required
	
	// Instance configuration
	MaxNondefActions int
	MaxHorizon       int
	
	// State
	State []CourseStatus
	Rand  *rand.Rand
}

// InstanceJSON represents the JSON format for instance configuration
type InstanceJSON struct {
	COURSES              []string         `json:"COURSES"`
	PREREQUISITES        map[string][]int `json:"PREREQUISITES"`
	PROGRAM_REQUIREMENTS []int            `json:"PROGRAM_REQUIREMENTS"`
	MaxNondefActions     int              `json:"max-nondef-actions"`
	MaxHorizon           int              `json:"max-horizon"`
}

// NewAcademicAdvisingMDP creates a new MDP instance
func NewAcademicAdvisingMDP(
	courseNames []string,
	prerequisites [][]bool,
	programRequirements []bool,
	maxNondefActions int,
	maxHorizon int,
	priorProbPassNoPrereq float64,
	priorProbPass float64,
	courseCost float64,
	courseRetakeCost float64,
	programIncompletePenalty float64,
	seed int64,
) *AcademicAdvisingMDP {
	numCourses := len(courseNames)
	
	return &AcademicAdvisingMDP{
		PriorProbPassNoPrereq:    priorProbPassNoPrereq,
		PriorProbPass:            priorProbPass,
		CourseCost:               courseCost,
		CourseRetakeCost:         courseRetakeCost,
		ProgramIncompletePenalty: programIncompletePenalty,
		CourseNames:              courseNames,
		Prerequisites:            prerequisites,
		ProgramRequirements:      programRequirements,
		MaxNondefActions:         maxNondefActions,
		MaxHorizon:               maxHorizon,
		State:                    make([]CourseStatus, numCourses),
		Rand:                     rand.New(rand.NewSource(seed)),
	}
}

// NewInstance2 creates the specific instance from nf_academic_advising_inst_mdp__2
func NewInstance2(seed int64) *AcademicAdvisingMDP {
	courseNames := []string{
		"CS11", "CS12", "CS21", "CS22", "CS31", 
		"CS32", "CS41", "CS42", "CS51", "CS52",
	}
	
	numCourses := len(courseNames)
	prereqs := make([][]bool, numCourses)
	for i := range prereqs {
		prereqs[i] = make([]bool, numCourses)
	}
	
	// Helper to get course index by name
	courseIdx := func(name string) int {
		for i, n := range courseNames {
			if n == name {
				return i
			}
		}
		return -1
	}
	
	// Define prerequisites: PREREQ(c1, c2) means c1 is prereq of c2
	addPrereq := func(c1, c2 string) {
		prereqs[courseIdx(c1)][courseIdx(c2)] = true
	}
	
	addPrereq("CS11", "CS21")
	addPrereq("CS12", "CS21")
	addPrereq("CS21", "CS22")
	addPrereq("CS12", "CS22")
	addPrereq("CS11", "CS22")
	addPrereq("CS21", "CS31")
	addPrereq("CS12", "CS31")
	addPrereq("CS12", "CS32")
	addPrereq("CS21", "CS32")
	addPrereq("CS12", "CS41")
	addPrereq("CS21", "CS41")
	addPrereq("CS32", "CS41")
	addPrereq("CS31", "CS41")
	addPrereq("CS12", "CS42")
	addPrereq("CS11", "CS42")
	addPrereq("CS41", "CS42")
	addPrereq("CS11", "CS51")
	addPrereq("CS32", "CS51")
	addPrereq("CS42", "CS51")
	addPrereq("CS32", "CS52")
	addPrereq("CS22", "CS52")
	addPrereq("CS42", "CS52")
	
	// Define program requirements
	programReqs := make([]bool, numCourses)
	programReqs[courseIdx("CS12")] = true
	programReqs[courseIdx("CS21")] = true
	programReqs[courseIdx("CS31")] = true
	programReqs[courseIdx("CS32")] = true
	programReqs[courseIdx("CS42")] = true
	programReqs[courseIdx("CS51")] = true
	programReqs[courseIdx("CS52")] = true
	
	// Use default values from RDDL domain
	return NewAcademicAdvisingMDP(
		courseNames,
		prereqs,
		programReqs,
		2,     // max-nondef-actions
		40,    // horizon
		0.99,  // PRIOR_PROB_PASS_NO_PREREQ
		0.99,  // PRIOR_PROB_PASS
		-1.0,  // COURSE_COST
		-2.0,  // COURSE_RETAKE_COST
		-5.0,  // PROGRAM_INCOMPLETE_PENALTY
		seed,
	)
}

// NewInstanceFromJSON creates an instance from JSON configuration
func NewInstanceFromJSON(jsonData []byte, seed int64) (*AcademicAdvisingMDP, error) {
	var instanceConfig InstanceJSON
	if err := json.Unmarshal(jsonData, &instanceConfig); err != nil {
		return nil, fmt.Errorf("failed to parse JSON: %w", err)
	}
	
	numCourses := len(instanceConfig.COURSES)
	
	// Build prerequisite matrix from JSON format
	// JSON format: "0": [2, 3, 7, 8] means course 0 is a prereq of courses 2, 3, 7, 8
	prereqs := make([][]bool, numCourses)
	for i := range prereqs {
		prereqs[i] = make([]bool, numCourses)
	}
	
	for prereqIdxStr, dependentCourses := range instanceConfig.PREREQUISITES {
		var prereqIdx int
		fmt.Sscanf(prereqIdxStr, "%d", &prereqIdx)
		for _, depIdx := range dependentCourses {
			prereqs[prereqIdx][depIdx] = true
		}
	}
	
	// Build program requirements array
	programReqs := make([]bool, numCourses)
	for _, reqIdx := range instanceConfig.PROGRAM_REQUIREMENTS {
		programReqs[reqIdx] = true
	}
	
	// Use default values from RDDL domain specification
	return NewAcademicAdvisingMDP(
		instanceConfig.COURSES,
		prereqs,
		programReqs,
		instanceConfig.MaxNondefActions,
		instanceConfig.MaxHorizon,
		0.99,  // PRIOR_PROB_PASS_NO_PREREQ (default)
		0.99,  // PRIOR_PROB_PASS (default)
		-1.0,  // COURSE_COST (default)
		-2.0,  // COURSE_RETAKE_COST (default)
		-5.0,  // PROGRAM_INCOMPLETE_PENALTY (default)
		seed,
	), nil
}

// NewInstanceFromJSONFile creates an instance from a JSON file
func NewInstanceFromJSONFile(filename string, seed int64) (*AcademicAdvisingMDP, error) {
	data, err := os.ReadFile(filename)
	if err != nil {
		return nil, fmt.Errorf("failed to read file: %w", err)
	}
	return NewInstanceFromJSON(data, seed)
}

// Step executes an action (taking courses) and returns (newState, reward, done)
// action is a slice of bools indicating which courses to take this semester
func (mdp *AcademicAdvisingMDP) Step(action []bool) ([]CourseStatus, float64, bool) {
	if len(action) != len(mdp.CourseNames) {
		panic("Action slice length must match number of courses")
	}
	
	// Calculate reward before state transition
	reward := mdp.Reward(action)
	
	// Update state for each course being taken
	for c := range mdp.CourseNames {
		if action[c] && !mdp.State[c].Passed {
			// Determine pass probability based on prerequisites
			passProb := mdp.calculatePassProbability(c)
			
			// Stochastic outcome: does student pass?
			mdp.State[c].Passed = mdp.Rand.Float64() < passProb
			mdp.State[c].Taken = true
		} else if action[c] && mdp.State[c].Passed {
			// Already passed, just mark as taken (for retake cost tracking)
			mdp.State[c].Taken = true
		}
	}
	
	// Check if program is complete (terminal condition)
	done := mdp.isProgramComplete()
	
	return mdp.State, reward, done
}

// Reward calculates the reward based on RDDL specification
func (mdp *AcademicAdvisingMDP) Reward(action []bool) float64 {
	reward := 0.0
	
	// Sum of course costs for newly taken courses
	for c := range mdp.CourseNames {
		if action[c] && !mdp.State[c].Taken {
			reward += mdp.CourseCost
		}
	}
	
	// Sum of retake costs for courses being retaken
	for c := range mdp.CourseNames {
		if action[c] && mdp.State[c].Taken {
			reward += mdp.CourseRetakeCost
		}
	}
	
	// Penalty if program is incomplete
	if !mdp.isProgramComplete() {
		reward += mdp.ProgramIncompletePenalty
	}
	
	return reward
}

// calculatePassProbability computes pass probability based on prerequisites
// Formula from RDDL:
// - If no prereqs exist: use PRIOR_PROB_PASS_NO_PREREQ
// - Otherwise: PRIOR_PROB_PASS + (1 - PRIOR_PROB_PASS) * (prereqs_passed / (1 + total_prereqs))
func (mdp *AcademicAdvisingMDP) calculatePassProbability(courseIdx int) float64 {
	// Count total prerequisites and how many are passed
	totalPrereqs := 0
	prereqsPassed := 0
	
	for c := range mdp.CourseNames {
		if mdp.Prerequisites[c][courseIdx] {
			totalPrereqs++
			if mdp.State[c].Passed {
				prereqsPassed++
			}
		}
	}
	
	// If no prerequisites, use the no-prereq probability
	if totalPrereqs == 0 {
		return mdp.PriorProbPassNoPrereq
	}
	
	// Otherwise use the formula with prereq adjustment
	priorProb := mdp.PriorProbPass
	adjustment := (1.0 - priorProb) * (float64(prereqsPassed) / float64(1+totalPrereqs))
	return priorProb + adjustment
}

// isProgramComplete checks if all program requirements are satisfied
func (mdp *AcademicAdvisingMDP) isProgramComplete() bool {
	for c := range mdp.CourseNames {
		if mdp.ProgramRequirements[c] && !mdp.State[c].Passed {
			return false
		}
	}
	return true
}

// Reset resets the MDP to initial state
func (mdp *AcademicAdvisingMDP) Reset() {
	mdp.State = make([]CourseStatus, len(mdp.CourseNames))
}

// PrintState prints the current state in a readable format
func (mdp *AcademicAdvisingMDP) PrintState() {
	fmt.Println("Current State:")
	for i, name := range mdp.CourseNames {
		status := mdp.State[i]
		reqMark := ""
		if mdp.ProgramRequirements[i] {
			reqMark = " [REQ]"
		}
		fmt.Printf("  %s%s: Taken=%v, Passed=%v\n", name, reqMark, status.Taken, status.Passed)
	}
	fmt.Printf("Program Complete: %v\n\n", mdp.isProgramComplete())
}

// GetAvailableCourses returns indices of courses that can be taken (prereqs met)
func (mdp *AcademicAdvisingMDP) GetAvailableCourses() []int {
	available := []int{}
	for c := range mdp.CourseNames {
		if mdp.State[c].Passed {
			continue // Already passed, skip
		}
		
		// Check if all prerequisites are met
		allPrereqsMet := true
		for p := range mdp.CourseNames {
			if mdp.Prerequisites[p][c] && !mdp.State[p].Passed {
				allPrereqsMet = false
				break
			}
		}
		
		if allPrereqsMet {
			available = append(available, c)
		}
	}
	return available
}

// Example usage
func main() {
	// Example 1: Load from JSON string
	jsonStr := `{"COURSES":["CS11","CS12","CS21","CS22","CS31","CS32","CS41","CS42","CS51","CS52"],"PREREQUISITES":{"0":[2,3,7,8],"1":[2,3,4,5,6,7],"2":[3,4,5,6],"3":[9],"4":[6],"5":[6,8,9],"6":[7],"7":[8,9]},"PROGRAM_REQUIREMENTS":[1,2,4,5,7,8,9],"max-nondef-actions":2,"max-horizon":40}`
	
	mdp, err := NewInstanceFromJSON([]byte(jsonStr), 42)
	if err != nil {
		fmt.Printf("Error creating instance: %v\n", err)
		return
	}
	
	fmt.Println("=== Academic Advising MDP - Loaded from JSON ===")
	fmt.Printf("Horizon: %d, Discount: 1.0, Max non-default actions: %d\n",
		mdp.MaxHorizon, mdp.MaxNondefActions)
	fmt.Printf("Parameters: CourseCost=%.1f, RetakeCost=%.1f, IncompletePenalty=%.1f\n\n",
		mdp.CourseCost, mdp.CourseRetakeCost, mdp.ProgramIncompletePenalty)
	
	mdp.PrintState()
	
	totalReward := 0.0
	
	// Semester 1: Take two intro courses (CS11 and CS12, which have no prereqs)
	fmt.Println("=== Semester 1 ===")
	action := make([]bool, len(mdp.CourseNames))
	action[0] = true // CS11
	action[1] = true // CS12
	
	state, reward, done := mdp.Step(action)
	totalReward += reward
	fmt.Printf("Action: Take CS11, CS12\n")
	fmt.Printf("Reward: %.2f, Total: %.2f, Done: %v\n", reward, totalReward, done)
	mdp.PrintState()
	
	// Semester 2: Take available courses
	fmt.Println("=== Semester 2 ===")
	available := mdp.GetAvailableCourses()
	fmt.Printf("Available courses: ")
	for _, idx := range available {
		fmt.Printf("%s ", mdp.CourseNames[idx])
	}
	fmt.Println()
	
	action = make([]bool, len(mdp.CourseNames))
	if len(available) > 0 {
		action[available[0]] = true
		if len(available) > 1 {
			action[available[1]] = true
		}
	}
	
	state, reward, done = mdp.Step(action)
	totalReward += reward
	fmt.Printf("Reward: %.2f, Total: %.2f, Done: %v\n", reward, totalReward, done)
	mdp.PrintState()
	
	// Example 2: Load from file (uncomment to use)
	// mdp2, err := NewInstanceFromJSONFile("instance.json", 42)
	// if err != nil {
	//     fmt.Printf("Error loading file: %v\n", err)
	//     return
	// }
}
