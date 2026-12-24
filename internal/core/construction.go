package core

import (
	"math"
	"math/rand"
	"slices"
	"sync"
)

// buildSearchableGraph constructs all HNSW layers for the vectors already
// owned by idx. Following FastHNSW, every node's maximum layer is assigned
// first, construction data is relabeled by descending layer, and layer i is
// built over the complete prefix D_i = {u | level(u) >= i}.
func (idx *Index) buildSearchableGraph() error {
	levels := assignLevels(idx.count, idx.cfg.M, idx.cfg.Seed)
	maxLayer := maxAssignedLayer(levels)
	layout := buildConstructionLayout(levels, maxLayer)
	constructionVectors := copyLayoutVectors(layout.labels, idx.vectors, idx.dim)
	entryPoint := selectEntryPointFromLayout(layout, maxLayer, idx.cfg.Seed)

	layers := make([][][]int, maxLayer+1)
	for layer := maxLayer; layer >= 0; layer-- {
		labels := layout.labels[:layout.layerCounts[layer]]
		layerVectors := constructionVectors[:len(labels)*idx.dim]
		localAdjacency, err := buildHNSWLayer(
			layer,
			labels,
			layerVectors,
			idx.dim,
			idx.cfg,
			layerMaxDegree(idx.cfg, layer),
		)
		if err != nil {
			return err
		}
		layers[layer] = mapLayerAdjacencyToGlobal(localAdjacency, labels, idx.count)
	}

	idx.levels = levels
	idx.layers = layers
	idx.entryPoint = entryPoint
	idx.maxLayer = maxLayer
	idx.graphReady = true
	return nil
}

// constructionLayout is the Algorithm 7 relabeling layout: labels maps
// construction-local ids to original node ids, and layerCounts[i] is the
// prefix length for D_i = {u | level(u) >= i}.
type constructionLayout struct {
	labels      []int
	layerCounts []int
}

// buildConstructionLayout groups nodes by descending level so every layer is a
// contiguous prefix of the construction buffers. This mirrors the relabeling
// order of Algorithm 7 without changing the index's external node ids.
func buildConstructionLayout(levels []int, maxLayer int) constructionLayout {
	labels := make([]int, 0, len(levels))
	layerCounts := make([]int, maxLayer+1)
	for layer := maxLayer; layer >= 0; layer-- {
		for id, assignedLayer := range levels {
			if assignedLayer == layer {
				labels = append(labels, id)
			}
		}
		layerCounts[layer] = len(labels)
	}

	return constructionLayout{
		labels:      labels,
		layerCounts: layerCounts,
	}
}

// copyLayoutVectors creates the construction-local vector buffer matching
// layout.labels, so each layer can use a contiguous prefix as in Algorithm 7.
func copyLayoutVectors(labels []int, vectors []float32, dim int) []float32 {
	out := make([]float32, len(labels)*dim)
	for localID, globalID := range labels {
		copy(out[localID*dim:(localID+1)*dim], vectorAt(vectors, dim, globalID))
	}
	return out
}

// selectEntryPointFromLayout picks a deterministic seeded-random node from the
// exact top-layer segment of a construction layout.
func selectEntryPointFromLayout(layout constructionLayout, layer int, seed int64) int {
	count := layout.layerCounts[layer]
	higherCount := 0
	if layer+1 < len(layout.layerCounts) {
		higherCount = layout.layerCounts[layer+1]
	}
	top := layout.labels[higherCount:count]
	if len(top) == 0 {
		return -1
	}
	rng := rand.New(rand.NewSource(mixSeed(seed, int64(layer), int64(len(top)))))
	return top[rng.Intn(len(top))]
}

// mapLayerAdjacencyToGlobal expands one layer's local-id adjacency table to the
// index-wide shape adjacency[globalNodeID] -> global neighbor ids. Nodes that
// are not present in the layer keep a nil adjacency slice.
func mapLayerAdjacencyToGlobal(localAdjacency [][]int, labels []int, totalCount int) [][]int {
	globalAdjacency := make([][]int, totalCount)
	for localID, neighbors := range localAdjacency {
		globalID := labels[localID]
		globalNeighbors := make([]int, len(neighbors))
		for i, localNeighborID := range neighbors {
			globalNeighbors[i] = labels[localNeighborID]
		}
		globalAdjacency[globalID] = globalNeighbors
	}
	return globalAdjacency
}

// assignLevels samples each node's maximum HNSW layer from the standard
// exponential distribution using one seeded PRNG stream.
func assignLevels(count int, maxDegree int, seed int64) []int {
	levels := make([]int, count)
	if count == 0 {
		return levels
	}

	rng := rand.New(rand.NewSource(seed))
	for id := range count {
		levels[id] = sampleLevel(rng, maxDegree)
	}
	return levels
}

func sampleLevel(rng *rand.Rand, maxDegree int) int {
	if maxDegree <= 1 {
		// The logarithmic sampler is undefined for M <= 1, so such sparse
		// configurations fall back to a single-layer graph.
		return 0
	}
	u := rng.Float64()
	if u == 0 {
		u = math.SmallestNonzeroFloat64
	}
	return int(-math.Log(u) / math.Log(float64(maxDegree)))
}

// maxAssignedLayer returns the highest sampled layer in a level table.
func maxAssignedLayer(levels []int) int {
	maxLayer := 0
	for _, level := range levels {
		if level > maxLayer {
			maxLayer = level
		}
	}
	return maxLayer
}

// levelSampler advances the level PRNG stream captured by assignLevels.
// AddVector reconstructs it after Load from cfg.Seed and count instead of
// persisting PRNG state.
type levelSampler struct {
	rng   *rand.Rand
	count int
}

func newLevelSampler(seed int64) *levelSampler {
	return &levelSampler{rng: rand.New(rand.NewSource(seed))}
}

func (s *levelSampler) advance(count int, maxDegree int) {
	for s.count < count {
		s.next(maxDegree)
	}
}

func (s *levelSampler) next(maxDegree int) int {
	s.count++
	return sampleLevel(s.rng, maxDegree)
}

const minApproxKNNGIterations = 4

// layerMaxDegree returns the HNSW degree bound for a layer: 2*M at the base
// layer and M above it.
func layerMaxDegree(cfg Config, layer int) int {
	if layer == 0 {
		return 2 * cfg.M
	}
	return cfg.M
}

// buildHNSWLayer builds one layer over labels and matching compact vectors.
// Layer-local ids are used throughout the construction pipeline; the caller
// maps the returned adjacency table back to global node ids. Tiny layers are
// made complete because their degree already fits the layer bound.
func buildHNSWLayer(layer int, labels []int, vectors []float32, dim int, cfg Config, maxDegree int) ([][]int, error) {
	if len(labels)-1 <= maxDegree {
		return buildCompleteLayer(labels, vectors, dim, cfg.Metric), nil
	}
	return buildIterNSGLayer(layer, labels, vectors, dim, cfg, maxDegree)
}

// buildCompleteLayer connects every node in a tiny layer to every other layer
// node. Neighbor order follows distance then global node id so the result is
// deterministic and independent of construction-local relabeling.
func buildCompleteLayer(labels []int, vectors []float32, dim int, metric Metric) [][]int {
	adjacency := make([][]int, len(labels))
	for sourceLocalID := range labels {
		source := vectorAt(vectors, dim, sourceLocalID)
		neighbors := make([]candidate, 0, len(labels)-1)
		for neighborLocalID := range labels {
			if neighborLocalID == sourceLocalID {
				continue
			}
			neighbors = append(neighbors, candidate{
				id:       neighborLocalID,
				distance: distance(metric, source, vectorAt(vectors, dim, neighborLocalID)),
			})
		}
		slices.SortFunc(neighbors, func(a, b candidate) int {
			return compareDistanceID(a.distance, labels[a.id], b.distance, labels[b.id])
		})
		adjacency[sourceLocalID] = candidateIDs(neighbors)
	}
	return adjacency
}

// buildIterNSGLayer builds one non-trivial layer using the IterNSG pipeline:
// approximate KNNG initialization, k-CNA candidate acquisition, candidate
// refinement against an alpha-pruned intermediate graph until the quality
// target is met, then final RNG pruning for the HNSW layer.
func buildIterNSGLayer(layer int, labels []int, vectors []float32, dim int, cfg Config, maxDegree int) ([][]int, error) {
	initialK := min(cfg.K0, len(labels)-1)
	candidateK := min(cfg.CandidateK, len(labels)-1)

	initialKNNG, err := approximateKNNGCandidates(
		vectors,
		dim,
		cfg.Metric,
		initialK,
		mixSeed(cfg.Seed, int64(layer), int64(len(labels))),
		approxKNNGIterations(cfg),
		cfg.Workers,
	)
	if err != nil {
		return nil, err
	}

	searchEf := min(cfg.ConstructionL, len(labels)-1)
	initialGraph := candidatesToAdjacency(initialKNNG)
	candidates := acquireCandidatesByGraphSearch(initialGraph, vectors, dim, cfg.Metric, candidateK, searchEf, cfg.Workers)

	refreshCfg := fastHNSWOptKCNAConfig(cfg, candidateK, searchEf, maxDegree)
	controlSeed := mixSeed(cfg.Seed, int64(layer), int64(candidateK))
	qualityCfg := candidateQualityConfig{
		TargetRecall: cfg.CandidateRecall,
		Controls:     cfg.CandidateControls,
		ControlIDs:   selectCandidateControls(len(labels), cfg.CandidateControls, controlSeed),
		Seed:         controlSeed,
		K:            candidateK,
		Workers:      cfg.Workers,
	}
	candidates, _, err = refineCandidatesUntilRecall(candidates, refreshCfg, qualityCfg, vectors, dim, cfg.Metric, cfg.Iterations)
	if err != nil {
		return nil, err
	}

	return buildFinalHNSWLayer(candidates, maxDegree, vectors, dim, cfg.Metric, cfg.Workers)
}

func buildFinalHNSWLayer(candidates [][]candidate, maxDegree int, vectors []float32, dim int, metric Metric, workers int) ([][]int, error) {
	return buildPrunedLayer(candidates, maxDegree, rngPruneMode(), vectors, dim, metric, workers)
}

// fastHNSWOptKCNAConfig maps the public construction config to one candidate
// refresh round. HNSW layers are RNG indexes: intermediate graphs are pruned
// without NSG-style DFS connectivity repair (paper Section 5.3).
func fastHNSWOptKCNAConfig(cfg Config, candidateK int, searchEf int, maxDegree int) optKCNAConfig {
	return optKCNAConfig{
		CandidateK:   candidateK,
		SearchEf:     searchEf,
		MaxDegree:    maxDegree,
		AlphaDegrees: cfg.Alpha,
		Workers:      cfg.Workers,
	}
}

// approxKNNGIterations derives the initializer effort from Iterations while
// keeping it independent of the IterNSG refinement loop count.
func approxKNNGIterations(cfg Config) int {
	rounds := cfg.Iterations * 2
	if rounds < minApproxKNNGIterations {
		return minApproxKNNGIterations
	}
	return rounds
}

// effectiveWorkerCount clamps a requested worker count to the available
// node-local work. Hot-path helpers treat non-positive values as sequential;
// normalizeConfig is the boundary that expands zero to the package default.
func effectiveWorkerCount(workers int, count int) int {
	if workers <= 1 || count <= 1 {
		return 1
	}
	return min(workers, count)
}

// parallelForNodes runs fn over node ids [0, count) using deterministic
// contiguous partitions. Worker i receives [i*count/workerCount,
// (i+1)*count/workerCount), so every node id is visited exactly once and the
// partition boundaries do not depend on scheduling. Callers must ensure fn
// writes only node-local output or worker-local scratch.
func parallelForNodes(count int, workers int, fn func(workerID int, nodeID int)) {
	workerCount := effectiveWorkerCount(workers, count)
	if workerCount == 1 {
		for nodeID := range count {
			fn(0, nodeID)
		}
		return
	}

	var wg sync.WaitGroup
	for workerID := range workerCount {
		start := workerID * count / workerCount
		end := (workerID + 1) * count / workerCount
		wg.Go(func() {
			for nodeID := start; nodeID < end; nodeID++ {
				fn(workerID, nodeID)
			}
		})
	}
	wg.Wait()
}

// parallelForNodesErr is the fallible variant of parallelForNodes. Errors are
// collected per node and returned in node-id order after all workers finish so
// callers observe the same error regardless of worker scheduling.
func parallelForNodesErr(count int, workers int, fn func(workerID int, nodeID int) error) error {
	workerCount := effectiveWorkerCount(workers, count)
	if workerCount == 1 {
		for nodeID := range count {
			if err := fn(0, nodeID); err != nil {
				return err
			}
		}
		return nil
	}

	errs := make([]error, count)
	var wg sync.WaitGroup
	for workerID := range workerCount {
		start := workerID * count / workerCount
		end := (workerID + 1) * count / workerCount
		wg.Go(func() {
			for nodeID := start; nodeID < end; nodeID++ {
				if err := fn(workerID, nodeID); err != nil {
					errs[nodeID] = err
				}
			}
		})
	}
	wg.Wait()

	for nodeID := range count {
		if errs[nodeID] != nil {
			return errs[nodeID]
		}
	}
	return nil
}

// mixSeed derives deterministic independent random streams from one user seed.
func mixSeed(seed int64, values ...int64) int64 {
	x := uint64(seed) + 0x9e3779b97f4a7c15
	for _, value := range values {
		x ^= uint64(value) + 0x9e3779b97f4a7c15 + (x << 6) + (x >> 2)
	}
	x ^= x >> 30
	x *= 0xbf58476d1ce4e5b9
	x ^= x >> 27
	x *= 0x94d049bb133111eb
	x ^= x >> 31
	return int64(x)
}

// splitmix64 derives pseudo-random ids without allocating a per-node
// math/rand source during KNNG initialization.
func splitmix64(x uint64) uint64 {
	x += 0x9e3779b97f4a7c15
	x ^= x >> 30
	x *= 0xbf58476d1ce4e5b9
	x ^= x >> 27
	x *= 0x94d049bb133111eb
	return x ^ (x >> 31)
}
