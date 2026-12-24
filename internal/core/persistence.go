package core

import (
	"fmt"
	"io"
	"math"
)

// save writes the index-owned representation directly: persistence preserves
// the exact graph that Search used before saving.
func (idx *Index) save(w io.Writer) error {
	if err := validatePersistableIndex(idx); err != nil {
		return err
	}

	if err := writeFull(w, persistenceMagic[:]); err != nil {
		return fmt.Errorf("fasthnsw: write persistence magic: %w", err)
	}
	if err := writeUint32(w, persistenceVersion); err != nil {
		return err
	}
	if err := writeUint32(w, uint32(idx.cfg.Metric)); err != nil {
		return err
	}
	if err := writeUint32(w, uint32(idx.dim)); err != nil {
		return err
	}
	if err := writeConfig(w, idx.cfg); err != nil {
		return err
	}
	if err := writeUint32(w, uint32(idx.count)); err != nil {
		return err
	}
	for _, value := range idx.vectors {
		if err := writeUint32(w, math.Float32bits(value)); err != nil {
			return err
		}
	}
	for _, level := range idx.levels {
		if err := writeUint32(w, uint32(level)); err != nil {
			return err
		}
	}
	if err := writeInt32(w, int32(idx.entryPoint)); err != nil {
		return err
	}
	if err := writeInt32(w, int32(idx.maxLayer)); err != nil {
		return err
	}
	if err := writeUint32(w, uint32(len(idx.layers))); err != nil {
		return err
	}
	for layer := range idx.layers {
		for sourceID := range idx.layers[layer] {
			neighbors := idx.layers[layer][sourceID]
			if err := writeUint32(w, uint32(len(neighbors))); err != nil {
				return err
			}
			for _, neighborID := range neighbors {
				if err := writeUint32(w, uint32(neighborID)); err != nil {
					return err
				}
			}
		}
	}
	return nil
}

// loadIndex reads a versioned binary index and validates the graph before it
// becomes searchable. Count and degree checks happen before large slices are
// allocated so corrupted input returns an error instead of driving unbounded
// allocation.
func loadIndex(r io.Reader) (*Index, error) {
	var magic [len(persistenceMagic)]byte
	if err := readFull(r, magic[:]); err != nil {
		return nil, fmt.Errorf("fasthnsw: read persistence magic: %w", err)
	}
	if magic != persistenceMagic {
		return nil, fmt.Errorf("fasthnsw: invalid persistence magic")
	}

	version, err := readUint32(r)
	if err != nil {
		return nil, fmt.Errorf("fasthnsw: read persistence version: %w", err)
	}
	if version != persistenceVersion {
		return nil, fmt.Errorf("fasthnsw: unsupported persistence version %d", version)
	}

	metricValue, err := readUint32(r)
	if err != nil {
		return nil, fmt.Errorf("fasthnsw: read metric: %w", err)
	}
	metric := Metric(metricValue)
	if !validMetric(metric) {
		return nil, fmt.Errorf("fasthnsw: unsupported metric %d", metricValue)
	}

	dimValue, err := readUint32(r)
	if err != nil {
		return nil, fmt.Errorf("fasthnsw: read dimension: %w", err)
	}
	dim, err := persistedPositiveInt(dimValue, "dimension", maxPersistedDimension)
	if err != nil {
		return nil, err
	}

	cfg, err := readConfig(r, metric, dim)
	if err != nil {
		return nil, err
	}

	countValue, err := readUint32(r)
	if err != nil {
		return nil, fmt.Errorf("fasthnsw: read vector count: %w", err)
	}
	count, err := persistedPositiveInt(countValue, "vector count", maxPersistedCount)
	if err != nil {
		return nil, err
	}
	vectorValues, err := checkedVectorValueCount(count, dim)
	if err != nil {
		return nil, err
	}

	vectors := make([]float32, vectorValues)
	for i := range vectors {
		bits, err := readUint32(r)
		if err != nil {
			return nil, fmt.Errorf("fasthnsw: read vector value %d: %w", i, err)
		}
		vectors[i] = math.Float32frombits(bits)
	}

	levels := make([]int, count)
	maxSeenLevel := 0
	for i := range levels {
		levelValue, err := readUint32(r)
		if err != nil {
			return nil, fmt.Errorf("fasthnsw: read level %d: %w", i, err)
		}
		level, err := persistedNonNegativeInt(levelValue, "level", maxPersistedLayers-1)
		if err != nil {
			return nil, err
		}
		levels[i] = level
		if level > maxSeenLevel {
			maxSeenLevel = level
		}
	}

	entryPoint, err := readInt32(r)
	if err != nil {
		return nil, fmt.Errorf("fasthnsw: read entry point: %w", err)
	}
	maxLayer, err := readInt32(r)
	if err != nil {
		return nil, fmt.Errorf("fasthnsw: read max layer: %w", err)
	}
	if maxLayer < 0 {
		return nil, fmt.Errorf("fasthnsw: max layer must be non-negative")
	}
	if int(maxLayer) >= maxPersistedLayers {
		return nil, fmt.Errorf("fasthnsw: max layer %d exceeds persistence limit %d", maxLayer, maxPersistedLayers-1)
	}

	layerCountValue, err := readUint32(r)
	if err != nil {
		return nil, fmt.Errorf("fasthnsw: read layer count: %w", err)
	}
	layerCount, err := persistedPositiveInt(layerCountValue, "layer count", maxPersistedLayers)
	if err != nil {
		return nil, err
	}
	if layerCount != int(maxLayer)+1 {
		return nil, fmt.Errorf("fasthnsw: layer count %d does not match max layer %d", layerCount, maxLayer)
	}

	layers := make([][][]int, layerCount)
	for layer := range layers {
		layers[layer] = make([][]int, count)
		for sourceID := range count {
			degreeValue, err := readUint32(r)
			if err != nil {
				return nil, fmt.Errorf("fasthnsw: read layer %d node %d degree: %w", layer, sourceID, err)
			}
			degree, err := persistedNonNegativeInt(degreeValue, "neighbor count", maxPersistedDegree)
			if err != nil {
				return nil, err
			}
			if degree > layerMaxDegree(cfg, layer) {
				return nil, fmt.Errorf("fasthnsw: layer %d node %d has degree %d above bound %d", layer, sourceID, degree, layerMaxDegree(cfg, layer))
			}
			var neighbors []int
			if degree > 0 {
				neighbors = make([]int, degree)
			}
			seen := make(map[int]bool, degree)
			for i := range neighbors {
				neighborValue, err := readUint32(r)
				if err != nil {
					return nil, fmt.Errorf("fasthnsw: read layer %d node %d neighbor %d: %w", layer, sourceID, i, err)
				}
				neighborID, err := persistedNonNegativeInt(neighborValue, "neighbor id", count-1)
				if err != nil {
					return nil, err
				}
				if neighborID == sourceID {
					return nil, fmt.Errorf("fasthnsw: layer %d node %d contains self-neighbor", layer, sourceID)
				}
				if seen[neighborID] {
					return nil, fmt.Errorf("fasthnsw: layer %d node %d contains duplicate neighbor %d", layer, sourceID, neighborID)
				}
				seen[neighborID] = true
				neighbors[i] = neighborID
			}
			layers[layer][sourceID] = neighbors
		}
	}

	idx := &Index{
		cfg:        cfg,
		vectors:    vectors,
		dim:        dim,
		count:      count,
		layers:     layers,
		levels:     levels,
		entryPoint: int(entryPoint),
		maxLayer:   int(maxLayer),
		graphReady: true,
	}
	if err := validateLoadedIndex(idx, maxSeenLevel); err != nil {
		return nil, err
	}
	return idx, nil
}

func validatePersistableIndex(idx *Index) error {
	if !idx.graphReady {
		return ErrIndexNotBuilt
	}
	if idx.count <= 0 {
		return fmt.Errorf("fasthnsw: index has no vectors")
	}
	if idx.dim <= 0 {
		return fmt.Errorf("fasthnsw: index dimension must be positive")
	}
	if idx.count > maxPersistedCount {
		return fmt.Errorf("fasthnsw: vector count %d exceeds persistence limit %d", idx.count, maxPersistedCount)
	}
	if idx.dim > maxPersistedDimension {
		return fmt.Errorf("fasthnsw: dimension %d exceeds persistence limit %d", idx.dim, maxPersistedDimension)
	}
	if _, err := checkedVectorValueCount(idx.count, idx.dim); err != nil {
		return err
	}
	if idx.maxLayer < 0 || idx.maxLayer >= maxPersistedLayers {
		return fmt.Errorf("fasthnsw: max layer %d out of persistence range", idx.maxLayer)
	}
	if err := validateGraphShape(idx.dim, idx.count, idx.vectors, idx.levels, idx.layers, idx.entryPoint, idx.maxLayer); err != nil {
		return err
	}
	if err := validatePersistedConfigForWrite(idx.cfg); err != nil {
		return err
	}
	return validateLayerAdjacency(idx.cfg, idx.levels, idx.layers, idx.count, idx.entryPoint, idx.maxLayer)
}

func validateLoadedIndex(idx *Index, maxSeenLevel int) error {
	if err := validateGraphShape(idx.dim, idx.count, idx.vectors, idx.levels, idx.layers, idx.entryPoint, idx.maxLayer); err != nil {
		return err
	}
	if idx.levels[idx.entryPoint] != idx.maxLayer {
		return fmt.Errorf("fasthnsw: entry point level %d does not match max layer %d", idx.levels[idx.entryPoint], idx.maxLayer)
	}
	if maxSeenLevel != idx.maxLayer {
		return fmt.Errorf("fasthnsw: max level in assignments %d does not match max layer %d", maxSeenLevel, idx.maxLayer)
	}
	return validateLayerAdjacency(idx.cfg, idx.levels, idx.layers, idx.count, idx.entryPoint, idx.maxLayer)
}

func validatePersistedConfigForWrite(cfg Config) error {
	if _, err := normalizeConfig(cfg); err != nil {
		return fmt.Errorf("fasthnsw: invalid index config: %w", err)
	}
	if cfg.M <= 0 || cfg.M > maxPersistedDegree {
		return fmt.Errorf("fasthnsw: M %d out of persistence range", cfg.M)
	}
	if cfg.EfConstruction <= 0 || cfg.EfConstruction > maxPersistedDegree {
		return fmt.Errorf("fasthnsw: EfConstruction %d out of persistence range", cfg.EfConstruction)
	}
	if cfg.K0 <= 0 || cfg.K0 > maxPersistedDegree {
		return fmt.Errorf("fasthnsw: K0 %d out of persistence range", cfg.K0)
	}
	if cfg.CandidateK <= 0 || cfg.CandidateK > maxPersistedDegree {
		return fmt.Errorf("fasthnsw: CandidateK %d out of persistence range", cfg.CandidateK)
	}
	if cfg.ConstructionL <= 0 || cfg.ConstructionL > maxPersistedDegree {
		return fmt.Errorf("fasthnsw: ConstructionL %d out of persistence range", cfg.ConstructionL)
	}
	if cfg.Iterations <= 0 || cfg.Iterations > maxPersistedDegree {
		return fmt.Errorf("fasthnsw: Iterations %d out of persistence range", cfg.Iterations)
	}
	if cfg.Workers <= 0 || cfg.Workers > maxPersistedDegree {
		return fmt.Errorf("fasthnsw: Workers %d out of persistence range", cfg.Workers)
	}
	if cfg.CandidateControls <= 0 || cfg.CandidateControls > maxPersistedDegree {
		return fmt.Errorf("fasthnsw: CandidateControls %d out of persistence range", cfg.CandidateControls)
	}
	return nil
}
