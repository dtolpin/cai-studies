package main

import (
	"bitbucket.org/dtolpin/gocai/domain/gridworld"
	"encoding/json"
	"log"
	"os"
)

func main() {
	var (
		name string
		gw   *gridworld.T
	)
	switch len(os.Args) {
	case 1:
		name = "instance.json"
	case 2:
		name = os.Args[1]
	}

	gw = gridworld.New(2, 3,
		gridworld.Landscape{
			gridworld.Goal:   {{1, 1}},
			gridworld.Wall:   {{0, 2}},
		},
		0.8)

	fname := name + ".json"
	file, err := os.Create(fname)
	if err != nil {
		log.Fatalf("failed to open '%s': %v", fname, err)
	}
	defer file.Close()

	encoder := json.NewEncoder(file)
	if err := encoder.Encode(gw); err != nil {
		log.Fatalf("failed to encode %v as JSON: %v", gw, err)
	}
}
