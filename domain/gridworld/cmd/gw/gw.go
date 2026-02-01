package main

import (
	"bitbucket.org/dtolpin/gocai/domain/gridworld"
	"bitbucket.org/dtolpin/gocai/domain/gridworld/render"
	"bitbucket.org/dtolpin/gocai/vsmc"
	"bitbucket.org/dtolpin/gocai/vsmc/trace"
	"bitbucket.org/dtolpin/gomlp/mlp"
	"bitbucket.org/dtolpin/infergo/infer"
	"encoding/json"
	"flag"
	"fmt"
	"gonum.org/v1/gonum/stat/distuv"
	"gonum.org/v1/plot"
	"gonum.org/v1/plot/plotter"
	"gonum.org/v1/plot/vg"
	"image/png"
	"log"
	"math"
	"os"
	"path/filepath"
	"strings"
)

type LocVar struct {
	i, j int
}

func (l *LocVar) Set(s string) error {
	_, err := fmt.Fscanf(strings.NewReader(s), "%d,%d", &l.i, &l.j)
    // 0,0 is the default
    l.i++
    l.j++
	return err
}

func (l *LocVar) String() string {
	return fmt.Sprintf("%d,%d", l.i, l.j)
}

var (
	NITER    = 100000
	NPLATEAU = 0
	NWARMUP  = 1000
	RATE     = 2e-5
	MINRATE  = 0.0 // default, depends on DECAY and NITER
	DECAY    = 0.0 // default, depends MINRATE and NITER
	COSINELR = false

	NSTEPS     = 20
	MSTEPS     = 0 // default, equals NSTEPS
	NPARTICLES = 10
	MPARTICLES = 10000
	MBINS      = 0 // default, depends on MPARTICLES

	TEMP      = 1.0
	ANNEALING = 1.0
	MINESS    = 0.2
	NODETPOL  = false
	NOSHADYN  = false

	NLAYERS = 2
	LRWIDTH = 64

	RSCALE = 1.0
	PSUCC  = 0.0             // default, taken from the instance
	L0     = &LocVar{0, 0} // default, taken from the instance


	IMGPATH = "."

	SAVEGRID  = false
	SHOWGUIDE = true
)

func init() {
	flag.Usage = func() {
		fmt.Printf("gw [OPTIONS] [INSTANCE.json]\n")
		flag.PrintDefaults()
	}

	flag.IntVar(&NITER, "niter", NITER,
		"number of optimization iterations")
	flag.IntVar(&NPLATEAU, "nplateau", NPLATEAU,
		"plateau size")
	flag.IntVar(&NWARMUP, "nwarmup", NWARMUP,
		"plateau warmup")
	flag.Float64Var(&RATE, "rate", RATE,
		"learning rate")
	flag.Float64Var(&MINRATE, "minrate", MINRATE,
		"minimum learning rate (default depens on rate and decay)")
	flag.Float64Var(&DECAY, "decay", DECAY,
		"learning rate decay (default depens on rate and minrate)")
	flag.BoolVar(&COSINELR, "cosinelr", COSINELR,
		"cosine annealing")
	flag.IntVar(&NPARTICLES, "nparticles", NPARTICLES,
		"number of SMC particles")
	flag.IntVar(&MPARTICLES, "mparticles", MPARTICLES,
		"number of evaluation particles")
	flag.IntVar(&MBINS, "mbins", MBINS,
		"number of bins in the return histogram (default depends on  nparticles)")
	flag.Float64Var(&TEMP, "temp", TEMP,
		"annealing temperature")
	flag.Float64Var(&ANNEALING, "annealing", ANNEALING,
		"annealing decay")
	flag.Float64Var(&MINESS, "miness", MINESS,
		"ESS to trigger SMC resampling")
	flag.BoolVar(&NODETPOL, "no-deterministic-policy", NODETPOL,
		"deterministic policies not enforced")
	flag.BoolVar(&NOSHADYN, "no-shared-dynamics", NOSHADYN,
		"stochastic dynamics not shared")
	flag.IntVar(&NSTEPS, "nsteps", NSTEPS,
		"number of MDP inference steps")
	flag.IntVar(&MSTEPS, "msteps", MSTEPS,
		"number of MDP evaluation steps")
	flag.IntVar(&NLAYERS, "nlayers", NLAYERS,
		"number of hidden layers in policy MLP")
	flag.IntVar(&LRWIDTH, "lrwidth", LRWIDTH,
		"hidden layer width of policy MLP")
	flag.Float64Var(&RSCALE, "rscale", RSCALE,
		"reward scale")
	flag.Float64Var(&PSUCC, "psucc", PSUCC,
		fmt.Sprintf("action success probability (default taken from instance)"))
	flag.Var(L0, "startloc", "initial location (default taken from instance)")
	flag.StringVar(&IMGPATH, "imgpath", IMGPATH,
		"path to instance renditions")
	flag.BoolVar(&SAVEGRID, "savegrid", SAVEGRID,
		"save grid image")
	flag.BoolVar(&SHOWGUIDE, "showguide", SHOWGUIDE,
		"show guide on visit maps")

	flag.Parse()
    L0.i--
    L0.j--

	if MINRATE == 0.0 {
		if DECAY == 0.0 {
			MINRATE = 0.1 * RATE
		} else {
			MINRATE = RATE * math.Pow(DECAY, float64(NITER))
		}
	}
	if DECAY == 0.0 {
		DECAY = math.Pow(MINRATE/RATE, 1/float64(NITER))
	}
	if MSTEPS == 0 {
		MSTEPS = NSTEPS
	}
	if NPLATEAU == 0 {
		NPLATEAU = NITER
	}
	if MBINS == 0 {
		MBINS = MPARTICLES / 1000
	}

	flag.VisitAll(func(f *flag.Flag) {
		fmt.Printf("-%s=%v (%v)\n", f.Name, f.Value, f.DefValue)
	})
}

// evaluate evaluates the guide,
// collecting visits along the way.
func evaluate(gw *gridworld.T, guide vsmc.Guide, fname string) float64 {
	probs := make([][][]float64, len(gw.Grid))
	for i := range probs {
		probs[i] = make([][]float64, len(gw.Grid[i]))
		for j := range gw.Grid[i] {
			state := gw.LocToState(i, j)
			probs[i][j] = guide.Probs(state)
		}
	}

	visits := make([][]int, len(gw.Grid))
	for i := range visits {
		visits[i] = make([]int, len(gw.Grid[i]))
	}
	er := 0.0
	rs := []float64{}
	for range MPARTICLES {
		state := gw.S0
		pvisits := make([][]int, len(gw.Grid))
		for i := range pvisits {
			pvisits[i] = make([]int, len(gw.Grid[i]))
		}
		i, j := gw.StateToLoc(state)
		pvisits[i][j] = 1
		r := 0.0
		for range MSTEPS {
			// Should be aprobs := guide.Probs(state), but this way is
			// much faster
			aprobs := probs[i][j]
			action := int(distuv.NewCategorical(aprobs, nil).Rand())
			state_ := gw.Step(state, action)
			r += gw.Reward(state, action, state_)
			state = state_
			i, j := gw.StateToLoc(state)
			pvisits[i][j] = 1
		}
		for i := range visits {
			for j := range visits[i] {
				visits[i][j] += pvisits[i][j]
			}
		}
		er += r
		rs = append(rs, r)

	}
	er /= float64(MPARTICLES)
	if RSCALE != 0 {
		er /= RSCALE
	}

	// Render visit distribution
	img := render.Grid(gw.Grid)
	img = render.Visits(img, visits, L0.i, L0.j)
	if SHOWGUIDE {
		for i := range gw.Grid {
			for j := range gw.Grid[i] {
				if gw.Grid[i][j] == gridworld.Swamp ||
					gw.Grid[i][j] == gridworld.Goal {
					for k := range probs[i][j] {
						probs[i][j][k] = 1.0 / float64(gridworld.NActions)

					}
				}
			}
		}
		img = render.Guide(img, probs)
	}

	imgFile, err := os.Create(fname + "-visits.png")
	if err != nil {
		log.Fatal(err)
	}
	defer imgFile.Close()

	if err := png.Encode(imgFile, img); err != nil {
		log.Fatal(err)
	}

	// Render return histogram
	p := plot.New()
	p.X.Label.Text = "return"
	p.Y.Label.Text = "density"

	hist, err := plotter.NewHist(plotter.Values(rs), MBINS)
	if err != nil {
		log.Fatal(err)
	}
	hist.Normalize(1.0)
	p.Add(hist)

	if err := p.Save(
		6*vg.Inch, 4*vg.Inch, fname+"-returns.png"); err != nil {
		log.Fatal(err)
	}

	// Also save returns in JSON
	rsFile, err := os.Create(fname + "-returns.json")
	if err != nil {
		log.Fatal(err)
	}
	defer rsFile.Close()

	rsEncoder := json.NewEncoder(rsFile)
	if err := rsEncoder.Encode(rs); err != nil {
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
	if PSUCC != 0.0 {
		gw.PSucc = PSUCC
	}
	gw.S0 = gw.LocToState(L0.i, L0.j)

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
	wids = append(wids, gw.StateSize())
	for range NLAYERS {
		wids = append(wids, LRWIDTH)
	}
	wids = append(wids, gw.NActions())
	log.Printf("wids = %d", wids)
	guide := vsmc.NewMLPGuide(mlp.New(wids))

	er := evaluate(gw, guide,
		filepath.Join(IMGPATH, name+"-initial"))
	log.Printf("initial expected return: %.3f", er)

	// Inference

	// SMC
	smc := vsmc.NewSMC(gw, guide, NSTEPS)
	smc.MinESS = MINESS
	smc.NoDeterministicPolicy = NODETPOL
	smc.NoSharedDynamics = NOSHADYN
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
		logpy := smc.Sweep(particles, temp, trace)
		opt.Step(e, guide.Θ)

		if iter == 0 {
			Elogpy = logpy
			ElogpyBest = logpy
		} else {
			Elogpy = gamma*Elogpy + (1-gamma)*logpy
		}
		if (iter+1)%min(100, NITER/10) == 0 {
			er := evaluate(gw, guide,
				filepath.Join(IMGPATH, name))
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

		if COSINELR {
			opt.Rate = MINRATE +
				0.5*(RATE-MINRATE)*(1.0+
					math.Cos(float64(iter+1)/float64(NITER)*math.Pi))
		} else {
			opt.Rate *= DECAY
		}
		temp *= ANNEALING
	}
	// Recall the best parameter vector encountered
	copy(guide.Θ, θBest)

	er = evaluate(gw, guide,
		filepath.Join(IMGPATH, name+"-final"))
	log.Printf("final: E(logpy): %.3f Er: %.3f", ElogpyBest, er)
}
