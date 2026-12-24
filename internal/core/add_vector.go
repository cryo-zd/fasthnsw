package core

import "fmt"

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
