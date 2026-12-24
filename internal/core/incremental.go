package core

import (
	"fmt"
	"slices"
)

// AddVector appends one vector to the index and inserts it with the standard
// HNSW insertion algorithm.
//
// Batch Build remains the FastHNSW construction path. AddVector is intended for
// incremental updates after Build, or for building a small index one vector at a
// time. It returns the assigned internal id, which is the previous vector
// count. Index mutation is not internally synchronized; callers must not run
// AddVector concurrently with Search, Save, or Build.
func (idx *Index) AddVector(vector []float32) (int, error) {
	if idx == nil {
		return -1, fmt.Errorf("fasthnsw: nil index")
	}
	if err := idx.validateAddVectorInput(vector); err != nil {
		return -1, err
	}
	if idx.count > 0 {
		if err := idx.validateGraphForMutation(); err != nil {
			return -1, err
		}
	}

	oldCount := idx.count
	dim := idx.dim
	if dim == 0 {
		dim = idx.cfg.Dim
	}
	if dim == 0 {
		dim = len(vector)
	}

	stored, err := prepareStoredVector(vector, dim, idx.cfg.Metric)
	if err != nil {
		return -1, err
	}
	level := idx.nextIncrementalLevel()

	if oldCount == 0 {
		idx.vectors = append(idx.vectors[:0], stored...)
		idx.dim = dim
		idx.count = 1
		idx.cfg.Dim = dim
		idx.levels = []int{level}
		idx.layers = make([][][]int, level+1)
		for layer := range idx.layers {
			idx.layers[layer] = make([][]int, 1)
		}
		idx.entryPoint = 0
		idx.maxLayer = level
		idx.graphReady = true
		return 0, nil
	}

	idx.vectors = append(idx.vectors, stored...)
	idx.count = oldCount + 1
	idx.levels = append(idx.levels, level)
	idx.expandLayersForNewNode(level)
	if err := idx.insertStandardHNSWNode(oldCount, level, effectiveStandardEfConstruction(idx.cfg), &graphSearchScratch{}); err != nil {
		idx.graphReady = false
		idx.levelSampler = nil
		return -1, err
	}
	idx.graphReady = true
	return oldCount, nil
}

func (idx *Index) validateAddVectorInput(vector []float32) error {
	dim := idx.dim
	if dim == 0 {
		dim = idx.cfg.Dim
	}
	return validateVector(vector, dim, "vector")
}

func prepareStoredVector(vector []float32, dim int, metric Metric) ([]float32, error) {
	stored := make([]float32, dim)
	switch metric {
	case MetricL2:
		copy(stored, vector)
		return stored, nil
	case MetricCosine:
		if err := normalizeInto(stored, vector); err != nil {
			return nil, fmt.Errorf("fasthnsw: vector: %w", err)
		}
		return stored, nil
	default:
		return nil, fmt.Errorf("fasthnsw: unsupported metric %d", metric)
	}
}

func (idx *Index) nextIncrementalLevel() int {
	if idx.levelSampler == nil || idx.levelSampler.count != idx.count {
		idx.levelSampler = newLevelSampler(idx.cfg.Seed)
		idx.levelSampler.advance(idx.count, idx.cfg.M)
	}
	return idx.levelSampler.next(idx.cfg.M)
}

func (idx *Index) expandLayersForNewNode(level int) {
	newCount := idx.count
	for layer := range idx.layers {
		idx.layers[layer] = append(idx.layers[layer], nil)
	}
	for layer := len(idx.layers); layer <= level; layer++ {
		idx.layers = append(idx.layers, make([][]int, newCount))
	}
}

// BuildStandardHNSWForBenchmark builds a standard incremental HNSW index for
// internal algorithm comparisons. It lives in core because it reuses the
// unexported graph-search and scratch machinery; it is not exposed by the
// public facade package, where Index.Build remains the FastHNSW path.
func BuildStandardHNSWForBenchmark(cfg Config, vectors [][]float32) (*Index, error) {
	cfg = standardHNSWComparableConfig(cfg)
	idx, err := New(cfg)
	if err != nil {
		return nil, err
	}
	if err := idx.loadVectors(vectors); err != nil {
		return nil, err
	}
	if err := idx.buildStandardHNSWGraph(); err != nil {
		idx.resetSearchableGraph()
		return nil, err
	}
	return idx, nil
}

func standardHNSWComparableConfig(cfg Config) Config {
	constructionL := cfg.ConstructionL
	if constructionL == 0 {
		constructionL = cfg.EfConstruction
	}
	if constructionL > 0 && cfg.CandidateK > constructionL {
		// CandidateK is FastHNSW-specific. Standard HNSW only needs
		// efConstruction, so internal baseline callers should not have to tune
		// unrelated FastHNSW candidate fields to run a fair comparison.
		cfg.CandidateK = constructionL
	}
	return cfg
}

// buildStandardHNSWGraph implements the original incremental HNSW insertion
// algorithm. Nodes are inserted in input-id order, upper layers use greedy
// ef=1 descent, and construction layers use efConstruction search followed by
// Algorithm 4's neighbor-selection heuristic.
func (idx *Index) buildStandardHNSWGraph() error {
	if idx.count == 0 {
		return fmt.Errorf("fasthnsw: vectors must not be empty")
	}

	levels := assignLevels(idx.count, idx.cfg.M, idx.cfg.Seed)
	maxAllocatedLayer := maxAssignedLayer(levels)
	layers := make([][][]int, maxAllocatedLayer+1)
	for layer := range layers {
		layers[layer] = make([][]int, idx.count)
	}

	idx.levels = levels
	idx.layers = layers
	idx.entryPoint = 0
	idx.maxLayer = levels[0]
	idx.graphReady = true
	idx.levelSampler = nil

	efConstruction := effectiveStandardEfConstruction(idx.cfg)
	var scratch graphSearchScratch
	for nodeID := 1; nodeID < idx.count; nodeID++ {
		if err := idx.insertStandardHNSWNode(nodeID, levels[nodeID], efConstruction, &scratch); err != nil {
			idx.graphReady = false
			return err
		}
	}
	idx.graphReady = true
	return nil
}

func effectiveStandardEfConstruction(cfg Config) int {
	return max(cfg.ConstructionL, cfg.M)
}

func (idx *Index) insertStandardHNSWNode(nodeID int, nodeLevel int, efConstruction int, scratch *graphSearchScratch) error {
	if nodeID == 0 {
		return nil
	}
	if idx.entryPoint < 0 || idx.entryPoint >= idx.count {
		return fmt.Errorf("fasthnsw: entry point %d out of range", idx.entryPoint)
	}
	if nodeLevel >= len(idx.layers) {
		return fmt.Errorf("fasthnsw: node level %d exceeds layer count %d", nodeLevel, len(idx.layers))
	}
	if scratch == nil {
		scratch = &graphSearchScratch{}
	}

	query := vectorAt(idx.vectors, idx.dim, nodeID)
	oldMaxLayer := idx.maxLayer
	currentEntries := []int{idx.entryPoint}

	for layer := oldMaxLayer; layer > nodeLevel; layer-- {
		results := graphSearchLayerFromEntries(idx.layers[layer], idx.vectors, idx.dim, idx.cfg.Metric, currentEntries, query, 1, scratch)
		if len(results) > 0 {
			currentEntries = resultIDs(results)
		}
	}

	minLayer := min(nodeLevel, oldMaxLayer)
	for layer := minLayer; layer >= 0; layer-- {
		candidates := graphSearchLayerFromEntries(idx.layers[layer], idx.vectors, idx.dim, idx.cfg.Metric, currentEntries, query, efConstruction, scratch)
		selected, err := selectStandardHNSWNeighbors(nodeID, candidates, layerMaxDegree(idx.cfg, layer), idx.layers[layer], idx.vectors, idx.dim, idx.cfg.Metric, false, false)
		if err != nil {
			return err
		}
		if err := connectStandardHNSWNeighbors(idx.layers[layer], nodeID, selected, layerMaxDegree(idx.cfg, layer), idx.vectors, idx.dim, idx.cfg.Metric); err != nil {
			return err
		}
		if len(candidates) > 0 {
			currentEntries = resultIDs(candidates)
		}
	}

	if nodeLevel > oldMaxLayer {
		idx.entryPoint = nodeID
		idx.maxLayer = nodeLevel
	}
	return nil
}

func connectStandardHNSWNeighbors(adjacency [][]int, sourceID int, neighbors []int, maxDegree int, vectors []float32, dim int, metric Metric) error {
	adjacency[sourceID] = append(adjacency[sourceID][:0], neighbors...)
	for _, neighborID := range neighbors {
		if neighborID < 0 || neighborID >= len(adjacency) {
			return fmt.Errorf("fasthnsw: neighbor id %d out of range [0,%d)", neighborID, len(adjacency))
		}
		adjacency[neighborID] = appendUniqueInt(adjacency[neighborID], sourceID)
		if len(adjacency[neighborID]) > maxDegree {
			candidates := resultsFromNeighborIDs(neighborID, adjacency[neighborID], vectors, dim, metric)
			shrunk, err := selectStandardHNSWNeighbors(neighborID, candidates, maxDegree, adjacency, vectors, dim, metric, false, false)
			if err != nil {
				return err
			}
			adjacency[neighborID] = shrunk
		}
	}
	return nil
}

// selectStandardHNSWNeighbors implements Algorithm 4
// SELECT-NEIGHBORS-HEURISTIC. The default baseline passes false for
// extendCandidates and keepPrunedConnections, matching the paper's core
// diversity heuristic without hnswlib-specific engineering extensions.
func selectStandardHNSWNeighbors(sourceID int, candidates []Result, maxDegree int, adjacency [][]int, vectors []float32, dim int, metric Metric, extendCandidates bool, keepPrunedConnections bool) ([]int, error) {
	if maxDegree <= 0 {
		return nil, fmt.Errorf("fasthnsw: maxDegree must be positive")
	}

	candidateList, err := normalizeStandardHNSWCandidates(sourceID, candidates, adjacency, vectors, dim, metric, extendCandidates)
	if err != nil {
		return nil, err
	}

	selected := make([]Result, 0, maxDegree)
	pruned := make([]Result, 0)
	for _, candidate := range candidateList {
		good := true
		for _, existing := range selected {
			if distance(metric, vectorAt(vectors, dim, candidate.ID), vectorAt(vectors, dim, existing.ID)) < candidate.Distance {
				good = false
				break
			}
		}
		if good {
			selected = append(selected, candidate)
			if len(selected) >= maxDegree {
				return resultIDs(selected), nil
			}
			continue
		}
		if keepPrunedConnections {
			pruned = append(pruned, candidate)
		}
	}

	if keepPrunedConnections {
		for _, candidate := range pruned {
			selected = append(selected, candidate)
			if len(selected) >= maxDegree {
				break
			}
		}
	}
	return resultIDs(selected), nil
}

func normalizeStandardHNSWCandidates(sourceID int, candidates []Result, adjacency [][]int, vectors []float32, dim int, metric Metric, extendCandidates bool) ([]Result, error) {
	count := len(vectors) / dim
	seen := make(map[int]Result, len(candidates))
	add := func(id int) error {
		if id == sourceID {
			return nil
		}
		if id < 0 || id >= count {
			return fmt.Errorf("fasthnsw: candidate id %d out of range [0,%d)", id, count)
		}
		result := resultForNode(vectors, dim, metric, id, vectorAt(vectors, dim, sourceID))
		if existing, ok := seen[id]; !ok || betterResult(result, existing) {
			seen[id] = result
		}
		return nil
	}

	for _, candidate := range candidates {
		if err := add(candidate.ID); err != nil {
			return nil, err
		}
		if extendCandidates {
			if candidate.ID < 0 || candidate.ID >= len(adjacency) {
				return nil, fmt.Errorf("fasthnsw: candidate id %d out of range [0,%d)", candidate.ID, len(adjacency))
			}
			for _, neighborID := range adjacency[candidate.ID] {
				if err := add(neighborID); err != nil {
					return nil, err
				}
			}
		}
	}

	out := make([]Result, 0, len(seen))
	for _, candidate := range seen {
		out = append(out, candidate)
	}
	slices.SortFunc(out, func(a, b Result) int {
		return compareDistanceID(a.Distance, a.ID, b.Distance, b.ID)
	})
	return out, nil
}

func resultsFromNeighborIDs(sourceID int, neighborIDs []int, vectors []float32, dim int, metric Metric) []Result {
	query := vectorAt(vectors, dim, sourceID)
	results := make([]Result, 0, len(neighborIDs))
	for _, neighborID := range neighborIDs {
		if neighborID == sourceID {
			continue
		}
		results = append(results, resultForNode(vectors, dim, metric, neighborID, query))
	}
	return results
}

func resultIDs(results []Result) []int {
	ids := make([]int, len(results))
	for i, result := range results {
		ids[i] = result.ID
	}
	return ids
}

func appendUniqueInt(values []int, value int) []int {
	if slices.Contains(values, value) {
		return values
	}
	return append(values, value)
}
