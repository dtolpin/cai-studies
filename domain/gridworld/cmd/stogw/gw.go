package main

import (
	"bitbucket.org/dtolpin/gocai/domain/gridworld"
	"bitbucket.org/dtolpin/gocai/domain/gridworld/render"
	"bitbucket.org/dtolpin/gocai/sto/vsmc"
	"bitbucket.org/dtolpin/gocai/sto/vsmc/trace"
	"bitbucket.org/dtolpin/gomlp/mlp"
	"bitbucket.org/dtolpin/infergo/infer"
	"encoding/json"
	"flag"
	"fmt"
	"gonum.org/v1/gonum/stat/distmv"
	"gonum.org/v1/gonum/stat/distuv"
	"image/png"
	"log"
	"os"
	"path/filepath"
	"strings"
)

type LocVar struct {
	i, j int
}

func (l *LocVar) Set(s string) error {
	_, err := fmt.Fscanf(strings.NewReader(s), "%d,%d", &l.i, &l.j)
	return err
}

func (l *LocVar) String() string {
	return fmt.Sprintf("%d,%d", l.i, l.j)
}

var (
	NITER    = 50000
	NPLATEAU = 0
	NWARMUP  = 100
	RATE     = 1e-4
	DECAY    = 0.0

	NSTEPS     = 20
	NPARTICLES = 0
	MPARTICLES = 10000

	TEMP      = 1.0
	UALPHA    = 0.0
	ANNEALING = 1.0
	MINESS    = 0.5
	MIXTURE   = false

	NLAYERS = 3
	LRWIDTH = 16

	RSCALE = 1.0
	PSUCC  = 0.0
	L0     = &LocVar{-1, -1}

	IMGPATH = "."

	SAVEGRID  = false
	SHOWGUIDE = true
)

func init() {
	flag.Usage = func() {
		fmt.Printf("stogw [OPTIONS] [INSTANCE.json]\n")
		flag.PrintDefaults()
	}

	flag.IntVar(&NITER, "niter", NITER,
		"number of optimization iterations (default 1 - 1/niter)")
	flag.IntVar(&NPLATEAU, "nplateau", NPLATEAU,
		"plateau size")
	flag.IntVar(&NWARMUP, "nwarmup", NWARMUP,
		"plateau warmup")
	flag.Float64Var(&RATE, "rate", RATE,
		"learning rate")
	flag.Float64Var(&DECAY, "decay", DECAY,
		"learning rate decay")
	flag.IntVar(&NPARTICLES, "nparticles", NPARTICLES,
		"number of SMC particles")
	flag.IntVar(&MPARTICLES, "mparticles", MPARTICLES,
		"number of evaluation particles")
	flag.Float64Var(&TEMP, "temp", TEMP,
		"annealing temperature, between 0 and 1")
	flag.Float64Var(&UALPHA, "ualpha", UALPHA,
		"concentration of Dirichlet prior (default 1/NActions)")
	flag.Float64Var(&ANNEALING, "annealing", ANNEALING,
		"annealing decay")
	flag.Float64Var(&MINESS, "miness", MINESS,
		"ESS to trigger SMC resampling")
	flag.BoolVar(&MIXTURE, "mixture", MIXTURE,
		"posterior over mixtures of policies")
	flag.IntVar(&NSTEPS, "nsteps", NSTEPS,
		"number of MDP steps")
	flag.IntVar(&NLAYERS, "nlayers", NLAYERS,
		"number of hidden layers in policy MLP")
	flag.IntVar(&LRWIDTH, "lrwidth", LRWIDTH,
		"hidden layer width of policy MLP")
	flag.Float64Var(&RSCALE, "rscale", RSCALE,
		"reward scale")
	flag.Float64Var(&PSUCC, "psucc", PSUCC,
		fmt.Sprintf("action success probability (default %.3f - take from instance)", PSUCC))
	flag.Var(L0, "startloc", "initial location")
	flag.StringVar(&IMGPATH, "imgpath", IMGPATH,
		"path to instance renditions")
	flag.BoolVar(&SAVEGRID, "savegrid", SAVEGRID,
		"save grid image")
	flag.BoolVar(&SHOWGUIDE, "showguide", SHOWGUIDE,
		"show guide on visit maps")

	flag.Parse()
	if DECAY == 0 {
		DECAY = 1.0 - 2.0/float64(NITER)
	}
	if NPLATEAU == 0 {
		NPLATEAU = NITER
	}
	if NPARTICLES == 0 {
		NPARTICLES = NSTEPS
	}
	if ANNEALING == 0 {
		ANNEALING = 1.0 - 2.0/float64(NITER)
	}

	flag.VisitAll(func(f *flag.Flag) {
		fmt.Printf("-%s=%v (%v)\n", f.Name, f.Value, f.DefValue)
	})
}

// evaluate evaluates the guide,
// collecting visits along the way.
func evaluate(gw *gridworld.T, guide *vsmc.MLPGuide, visfname string) float64 {
	// normalize all concentration vectors so that we can visualize
	// uncertainty
	Z := 0.0
	for i := range gw.Grid {
		for j := range gw.Grid[i] {
			state := gw.LocToState(i, j)
			alphas := guide.Alphas(state)
			asum := 0.0
			for k := range alphas {
				asum += alphas[k]
			}
			if Z < asum {
				Z = asum
			}
		}
	}

	probs := make([][][]float64, len(gw.Grid))
	for i := range gw.Grid {
		probs[i] = make([][]float64, len(gw.Grid[i]))
		for j := range gw.Grid[i] {
			state := gw.LocToState(i, j)
			alphas := guide.Alphas(state)
			probs[i][j] = make([]float64, len(alphas))
			for k := range probs[i][j] {
				probs[i][j][k] = alphas[k] / Z
			}
		}
	}

	visits := make([][]int, len(gw.Grid))
	for i := range visits {
		visits[i] = make([]int, len(gw.Grid[i]))
	}
	er := 0.0
	for range MPARTICLES {
		state := gw.S0
		pvisits := make([][]int, len(gw.Grid))
		for i := range pvisits {
			pvisits[i] = make([]int, len(gw.Grid[i]))
		}
		i, j := gw.StateToLoc(state)
		pvisits[i][j] = 1
		for range NSTEPS {
			alphas := guide.Alphas(state)
			aprobs := distmv.NewDirichlet(alphas, nil).Rand(nil)
			action := int(distuv.NewCategorical(aprobs, nil).Rand())
			state_ := gw.Step(state, action)
			er += gw.Reward(state, action, state_)
			state = state_
			x, y := gw.StateToLoc(state)
			pvisits[x][y] = 1

		}
		for i := range visits {
			for j := range visits[i] {
				visits[i][j] += pvisits[i][j]
			}
		}
	}
	er /= float64(MPARTICLES)
	if RSCALE != 0 {
		er /= RSCALE
	}

	// Render visit distribution
	img := render.Grid(gw.Grid)
	img = render.Visits(img, visits, L0.i, L0.j)
	if SHOWGUIDE {
		img = render.Guide(img, probs)
	}

	imgFile, err := os.Create(visfname)
	if err != nil {
		log.Fatal(err)
	}
	defer imgFile.Close()

	if err := png.Encode(imgFile, img); err != nil {
		log.Fatal(err)
	}

	return er
}

func main() {
	var (
		name string
		gw   *gridworld.T
	)
	switch flag.NArg() {
	case 0:
		// Run on built-in gridworld instance.
		name = "builtin"
		gw = gridworld.New(3, 6,
			gridworld.Landscape{
				gridworld.Meadow: {{1, 1}, {2, 3}, {2, 4}},
				gridworld.Goal:   {{2, 5}},
				gridworld.Wall:   {{0, 4}, {1, 4}},
			},
			0.8,
			RSCALE)
	case 1:
		fname := flag.Arg(0)
		name = strings.TrimSuffix(filepath.Base(fname), filepath.Ext(fname))
		gw = &gridworld.T{}
		file, err := os.Open(fname)
		if err != nil {
			log.Fatalf("failed to open '%s': %v", fname, err)
		}
		defer file.Close()

		decoder := json.NewDecoder(file)
		if err := decoder.Decode(gw); err != nil {
			log.Fatalf("failed to decode JSON: %v", err)
		}
		gw.RScale = RSCALE
	default:
		log.Fatalf("Expected 0 or 1 positional argument, got %v",
			flag.Args())
	}

	if L0.i == -1 && L0.j == -1 {
		L0.i, L0.j = gw.StateToLoc(gw.S0)
	} else {
		gw.S0 = gw.LocToState(L0.i, L0.j)
	}
	if UALPHA == 0.0 {
		UALPHA = 1 / float64(gw.NActions())
	}
	if PSUCC != 0.0 {
		gw.PSucc = PSUCC
	}

	log.Printf("instance %s: %+v", name, *gw)
	for j := range gw.Grid[0] {
		var row strings.Builder
		row.WriteString("grid: ")
		for i := range gw.Grid {
			row.WriteRune(
				rune("=^-|~*"[gw.Grid[i][len(gw.Grid[0])-j-1]]))
			row.WriteRune(' ')
		}
		log.Println(row.String())
	}

	// Render domain grid
	if SAVEGRID {
		img := render.Grid(gw.Grid)

		imgFile, err := os.Create(
			filepath.Join(IMGPATH, name+"-grid.png"))
		if err != nil {
			log.Fatal(err)
		}
		defer imgFile.Close()

		if err := png.Encode(imgFile, img); err != nil {
			log.Fatal(err)
		}
	}

	// Guide
	var wids []int
	wids = append(wids, gridworld.StateSize)
	for range NLAYERS {
		wids = append(wids, LRWIDTH)
	}
	wids = append(wids, gridworld.NActions)
	log.Printf("wids = %d", wids)
	guide := vsmc.NewMLPGuide(mlp.New(wids))

	er := evaluate(gw, guide,
		filepath.Join(IMGPATH, name+"-visits-initial.png"))
	log.Printf("initial expected return: %.3f", er)

	// Inference

	// SMC
	smc := vsmc.NewSMC(gw, guide, NSTEPS)
	smc.MinESS = MINESS
	smc.Mixture = MIXTURE
	particles := make([][]float64, NPARTICLES)
	trace := trace.New(NSTEPS, NPARTICLES, gw.StateSize())

	// Variational model
	//
	// The evidence model e wraps the trace and the guide, smc
	// writes to the trace, and e reads from it.
	e := vsmc.NewMLPEvd(trace, guide)

	opt := infer.Adam{Rate: RATE}

	// Progress report
	var (
		gamma  = 1 - 1/max(2, float64(min(100, NITER/10)))
		Elogpy float64
	)

	// Annealing
	temp := TEMP

	// Plateau cursor
	θBest := make([]float64, len(guide.Θ))
	copy(θBest, guide.Θ)
	ElogpyBest := 0.0
	plateau := 0
	for iter := range NITER {
		for ip := range particles {
			particles[ip] = gw.S0
		}
		// We can run smc with an annealing schedule,
		// in principle.
		logpy := smc.Sweep(particles, temp, UALPHA, trace)
		opt.Step(e, guide.Θ)

		if iter == 0 {
			Elogpy = logpy
			ElogpyBest = logpy
		} else {
			Elogpy = gamma*Elogpy + (1-gamma)*logpy
		}
		if (iter+1)%min(100, NITER/10) == 0 {
			er := evaluate(gw, guide,
				filepath.Join(IMGPATH, name+"-visits.png"))
			log.Printf(
				"iter %d: plateau %d: E(logpy): %.3f Er: %.3f",
				iter, plateau, Elogpy, er)
		}

		if Elogpy > ElogpyBest || iter < NWARMUP {
			ElogpyBest = Elogpy
			copy(θBest, guide.Θ)
			plateau = 0
		} else {
			plateau++
			if plateau == NPLATEAU {
				break
			}
		}

		opt.Rate *= DECAY
		temp *= ANNEALING
	}
	// Recall the best parameter vector encountered
	copy(guide.Θ, θBest)

	er = evaluate(gw, guide,
		filepath.Join(IMGPATH, name+"-visits-final.png"))
	log.Printf("final expected return: %.3f", er)
}
