package main

import (
	"fmt"
	"math/rand"
)

// CourseStatus tracks whether a course has been taken and passed
type CourseStatus struct {
	Taken  bool
	Passed bool
}

// Course represents a course with its parameters
type Course struct {
	Name                   string
	PriorProbPassNoPrereq  float64
	PriorProbPass          float64
	CourseCost             float64
	CourseRetakeCost       float64
	ProgramRequirement     bool
}

// AcademicAdvisingMDP represents the academic advising domain
type AcademicAdvisingMDP struct {
	Courses                  []Course
	Prerequisites            [][]bool // Prerequisites[i][j] = true if course i is prereq of course j
	State                    []CourseStatus
	ProgramIncompletePenalty float64
	Rand                     *rand.Rand
}

// NewAcademicAdvisingMDP creates a new MDP instance
func NewAcademicAdvisingMDP(seed int64) *AcademicAdvisingMDP {
	// Example configuration: 6 courses with prerequisite structure
	courses := []Course{
		{Name: "Intro CS", PriorProbPassNoPrereq: 0.85, PriorProbPass: 0.85, 
			CourseCost: -1, CourseRetakeCost: -2, ProgramRequirement: true},
		{Name: "Intro Math", PriorProbPassNoPrereq: 0.80, PriorProbPass: 0.80, 
			CourseCost: -1, CourseRetakeCost: -2, ProgramRequirement: true},
		{Name: "Data Structures", PriorProbPassNoPrereq: 0.99, PriorProbPass: 0.30, 
			CourseCost: -1, CourseRetakeCost: -2, ProgramRequirement: true},
		{Name: "Calculus", PriorProbPassNoPrereq: 0.99, PriorProbPass: 0.35, 
			CourseCost: -1, CourseRetakeCost: -2, ProgramRequirement: true},
		{Name: "Algorithms", PriorProbPassNoPrereq: 0.99, PriorProbPass: 0.25, 
			CourseCost: -1, CourseRetakeCost: -2, ProgramRequirement: true},
		{Name: "Senior Project", PriorProbPassNoPrereq: 0.99, PriorProbPass: 0.20, 
			CourseCost: -1, CourseRetakeCost: -2, ProgramRequirement: true},
	}
	
	numCourses := len(courses)
	prereqs := make([][]bool, numCourses)
	for i := range prereqs {
		prereqs[i] = make([]bool, numCourses)
	}
	
	// Define prerequisite structure: PREREQ(c1, c2) means c1 is a prereq of c2
	// Course 0 (Intro CS) is prereq for Course 2 (Data Structures)
	prereqs[0][2] = true
	// Course 1 (Intro Math) is prereq for Course 3 (Calculus)
	prereqs[1][3] = true
	// Courses 0 and 1 are prereqs for Course 4 (Algorithms)
	prereqs[0][4] = true
	prereqs[1][4] = true
	// Courses 2, 3, 4 are prereqs for Course 5 (Senior Project)
	prereqs[2][5] = true
	prereqs[3][5] = true
	prereqs[4][5] = true
	
	return &AcademicAdvisingMDP{
		Courses:                  courses,
		Prerequisites:            prereqs,
		State:                    make([]CourseStatus, numCourses),
		ProgramIncompletePenalty: -5.0,
		Rand:                     rand.New(rand.NewSource(seed)),
	}
}

// Step executes an action (taking courses) and returns (newState, reward, done)
// action is a slice of bools indicating which courses to take this semester
func (mdp *AcademicAdvisingMDP) Step(action []bool) ([]CourseStatus, float64, bool) {
	if len(action) != len(mdp.Courses) {
		panic("Action slice length must match number of courses")
	}
	
	// Calculate reward before state transition
	reward := mdp.Reward(action)
	
	// Update state for each course being taken
	for c := range mdp.Courses {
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
	for c := range mdp.Courses {
		if action[c] && !mdp.State[c].Taken {
			reward += mdp.Courses[c].CourseCost
		}
	}
	
	// Sum of retake costs for courses being retaken
	for c := range mdp.Courses {
		if action[c] && mdp.State[c].Taken {
			reward += mdp.Courses[c].CourseRetakeCost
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
	course := mdp.Courses[courseIdx]
	
	// Count total prerequisites and how many are passed
	totalPrereqs := 0
	prereqsPassed := 0
	
	for c := range mdp.Courses {
		if mdp.Prerequisites[c][courseIdx] {
			totalPrereqs++
			if mdp.State[c].Passed {
				prereqsPassed++
			}
		}
	}
	
	// If no prerequisites, use the no-prereq probability
	if totalPrereqs == 0 {
		return course.PriorProbPassNoPrereq
	}
	
	// Otherwise use the formula with prereq adjustment
	priorProb := course.PriorProbPass
	adjustment := (1.0 - priorProb) * (float64(prereqsPassed) / float64(1+totalPrereqs))
	return priorProb + adjustment
}

// isProgramComplete checks if all program requirements are satisfied
func (mdp *AcademicAdvisingMDP) isProgramComplete() bool {
	for c := range mdp.Courses {
		if mdp.Courses[c].ProgramRequirement && !mdp.State[c].Passed {
			return false
		}
	}
	return true
}

// Reset resets the MDP to initial state
func (mdp *AcademicAdvisingMDP) Reset() {
	mdp.State = make([]CourseStatus, len(mdp.Courses))
}

// PrintState prints the current state in a readable format
func (mdp *AcademicAdvisingMDP) PrintState() {
	fmt.Println("Current State:")
	for i, course := range mdp.Courses {
		status := mdp.State[i]
		fmt.Printf("  %s: Taken=%v, Passed=%v\n", course.Name, status.Taken, status.Passed)
	}
	fmt.Printf("Program Complete: %v\n\n", mdp.isProgramComplete())
}

// Example usage
func main() {
	mdp := NewAcademicAdvisingMDP(42)
	
	fmt.Println("=== Academic Advising MDP ===\n")
	mdp.PrintState()
	
	// Semester 1: Take intro courses (courses 0 and 1)
	action := make([]bool, len(mdp.Courses))
	action[0] = true // Intro CS
	action[1] = true // Intro Math
	
	state, reward, done := mdp.Step(action)
	fmt.Printf("Semester 1 - Taking: Intro CS, Intro Math\n")
	fmt.Printf("Reward: %.2f, Done: %v\n", reward, done)
	mdp.PrintState()
	
	// Semester 2: Take intermediate courses if prereqs passed
	action = make([]bool, len(mdp.Courses))
	if state[0].Passed {
		action[2] = true // Data Structures
	}
	if state[1].Passed {
		action[3] = true // Calculus
	}
	
	state, reward, done = mdp.Step(action)
	fmt.Printf("Semester 2 - Taking available intermediate courses\n")
	fmt.Printf("Reward: %.2f, Done: %v\n", reward, done)
	mdp.PrintState()
	
	// Semester 3: Try to take Algorithms if prereqs passed
	action = make([]bool, len(mdp.Courses))
	if state[0].Passed && state[1].Passed {
		action[4] = true // Algorithms
	}
	
	state, reward, done = mdp.Step(action)
	fmt.Printf("Semester 3 - Taking Algorithms\n")
	fmt.Printf("Reward: %.2f, Done: %v\n", reward, done)
	mdp.PrintState()
}
