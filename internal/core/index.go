package core

import (
	"errors"
	"fmt"
	"io"
)

// Index stores vectors and graph metadata for approximate nearest-neighbor
// search. Its fields are intentionally private to keep the public API stable.
type Index struct {
	cfg Config

	// vectors is a flat count*dim block, even though Build accepts [][]float32.
	// The flat layout improves locality for distance-heavy construction and
	// search, avoids retaining caller-owned slice backing arrays, and keeps
	// persistence a simple contiguous float block.
	vectors []float32
	dim     int
	count   int

	// layers stores HNSW adjacency as layers[layer][nodeID] -> neighbor ids.
	// Build populates this metadata through global layer-by-layer construction;
	// tests may still install hand-built graphs to isolate search behavior.
	layers     [][][]int
	levels     []int
	entryPoint int
	maxLayer   int
	graphReady bool

	// levelSampler is transient state for AddVector. It is reconstructed lazily
	// from cfg.Seed and count after Load, so it is intentionally not persisted.
	levelSampler *levelSampler

	// insertScratch is reused by AddVector's graph searches to avoid
	// reallocating the visited table and heaps on every insertion.
	insertScratch graphSearchScratch
}

// New creates an index with validated configuration.
func New(cfg Config) (*Index, error) {
	cfg, err := normalizeConfig(cfg)
	if err != nil {
		return nil, err
	}
	return &Index{cfg: cfg, entryPoint: -1, maxLayer: -1}, nil
}

// Build validates a dataset, copies it into the index-owned flat vector store,
// and constructs the searchable FastHNSW graph.
//
// The vectors are assigned ID 0 through len(vectors)-1 in the order they appear in the input.
func (idx *Index) Build(vectors [][]float32) error {
	if idx == nil {
		return fmt.Errorf("fasthnsw: nil index")
	}
	if err := idx.loadVectors(vectors); err != nil {
		return err
	}
	if err := idx.buildSearchableGraph(); err != nil {
		idx.resetSearchableGraph()
		return err
	}
	return nil
}

// loadVectors copies validated input into index storage and clears any
// previously searchable graph.
func (idx *Index) loadVectors(vectors [][]float32) error {
	flat, dim, err := FlattenVectors(vectors, idx.cfg.Dim, idx.cfg.Metric)
	if err != nil {
		return err
	}
	idx.vectors = flat
	idx.dim = dim
	idx.count = len(vectors)
	idx.cfg.Dim = dim
	idx.resetSearchableGraph()
	return nil
}

// resetSearchableGraph clears graph metadata when index-owned vectors are
// replaced. Graph invariants are established by construction code, not
// revalidated here.
func (idx *Index) resetSearchableGraph() {
	idx.layers = nil
	idx.levels = nil
	idx.entryPoint = -1
	idx.maxLayer = -1
	idx.graphReady = false
	idx.levelSampler = nil
	idx.insertScratch = graphSearchScratch{}
}

// Search returns the approximate nearest neighbors for query using HNSW graph
// traversal over the graph produced by Build.
func (idx *Index) Search(query []float32, k int, efSearch int) ([]Result, error) {
	if idx == nil {
		return nil, fmt.Errorf("fasthnsw: nil index")
	}
	if k <= 0 {
		return nil, fmt.Errorf("fasthnsw: k must be positive")
	}
	if efSearch <= 0 {
		return nil, fmt.Errorf("fasthnsw: efSearch must be positive")
	}
	if efSearch < k {
		return nil, fmt.Errorf("fasthnsw: efSearch must be greater than or equal to k")
	}
	dim := idx.cfg.Dim
	if idx.dim > 0 {
		dim = idx.dim
	}
	if err := validateVector(query, dim, "query"); err != nil {
		return nil, err
	}
	preparedQuery, err := prepareQuery(idx.cfg.Metric, query)
	if err != nil {
		return nil, err
	}
	if !idx.graphReady {
		return nil, ErrIndexNotBuilt
	}
	return idx.search(preparedQuery, k, efSearch)
}

// Save writes a versioned binary representation of the built index.
func (idx *Index) Save(w io.Writer) error {
	if idx == nil {
		return fmt.Errorf("fasthnsw: nil index")
	}
	if w == nil {
		return fmt.Errorf("fasthnsw: nil writer")
	}
	return idx.save(w)
}

// Load reads a versioned binary index representation written by Save.
func Load(r io.Reader) (*Index, error) {
	if r == nil {
		return nil, fmt.Errorf("fasthnsw: nil reader")
	}
	return loadIndex(r)
}

// validateGraphShape checks that index metadata and layer dimensions agree.
// It is the cheap invariant pass used before incremental mutation; full edge
// validation lives in validateLayerAdjacency at persistence boundaries.
func validateGraphShape(dim int, count int, vectors []float32, levels []int, layers [][][]int, entryPoint int, maxLayer int) error {
	if count <= 0 {
		return fmt.Errorf("fasthnsw: index has no vectors")
	}
	if dim <= 0 {
		return fmt.Errorf("fasthnsw: index dimension must be positive")
	}
	if len(vectors) != count*dim {
		return fmt.Errorf("fasthnsw: flat vector length %d does not match count*dim %d", len(vectors), count*dim)
	}
	if len(levels) != count {
		return fmt.Errorf("fasthnsw: level count %d does not match vector count %d", len(levels), count)
	}
	if entryPoint < 0 || entryPoint >= count {
		return fmt.Errorf("fasthnsw: entry point %d out of range", entryPoint)
	}
	if maxLayer < 0 || len(layers) != maxLayer+1 {
		return fmt.Errorf("fasthnsw: layer count %d does not match max layer %d", len(layers), maxLayer)
	}
	for layer, adjacency := range layers {
		if len(adjacency) != count {
			return fmt.Errorf("fasthnsw: layer %d adjacency length %d does not match vector count %d", layer, len(adjacency), count)
		}
	}
	return nil
}

// validateLayerAdjacency validates every layer edge: range, self/duplicate
// neighbors, layer membership, and the HNSW degree bound.
func validateLayerAdjacency(cfg Config, levels []int, layers [][][]int, count int, entryPoint int, maxLayer int) error {
	if len(levels) != count {
		return fmt.Errorf("fasthnsw: level count %d does not match vector count %d", len(levels), count)
	}
	if entryPoint < 0 || entryPoint >= count {
		return fmt.Errorf("fasthnsw: entry point %d out of range", entryPoint)
	}
	if len(layers) != maxLayer+1 {
		return fmt.Errorf("fasthnsw: layer count %d does not match max layer %d", len(layers), maxLayer)
	}
	for layer, adjacency := range layers {
		if len(adjacency) != count {
			return fmt.Errorf("fasthnsw: layer %d adjacency length %d does not match vector count %d", layer, len(adjacency), count)
		}
		maxDegree := layerMaxDegree(cfg, layer)
		for sourceID, neighbors := range adjacency {
			if levels[sourceID] < layer {
				if len(neighbors) != 0 {
					return fmt.Errorf("fasthnsw: layer %d node %d is below layer but has neighbors", layer, sourceID)
				}
				continue
			}
			if len(neighbors) > maxDegree {
				return fmt.Errorf("fasthnsw: layer %d node %d has degree %d above bound %d", layer, sourceID, len(neighbors), maxDegree)
			}
			seen := make(map[int]bool, len(neighbors))
			for _, neighborID := range neighbors {
				if neighborID < 0 || neighborID >= count {
					return fmt.Errorf("fasthnsw: layer %d node %d neighbor %d out of range", layer, sourceID, neighborID)
				}
				if neighborID == sourceID {
					return fmt.Errorf("fasthnsw: layer %d node %d contains self-neighbor", layer, sourceID)
				}
				if levels[neighborID] < layer {
					return fmt.Errorf("fasthnsw: layer %d node %d links to node %d below layer", layer, sourceID, neighborID)
				}
				if seen[neighborID] {
					return fmt.Errorf("fasthnsw: layer %d node %d contains duplicate neighbor %d", layer, sourceID, neighborID)
				}
				seen[neighborID] = true
			}
		}
	}
	if levels[entryPoint] < maxLayer {
		return fmt.Errorf("fasthnsw: entry point %d is below max layer %d", entryPoint, maxLayer)
	}
	return nil
}

// validateGraphForMutation guards AddVector before it mutates index state.
func (idx *Index) validateGraphForMutation() error {
	if !idx.graphReady {
		return ErrIndexNotBuilt
	}
	return validateGraphShape(idx.dim, idx.count, idx.vectors, idx.levels, idx.layers, idx.entryPoint, idx.maxLayer)
}

// ErrIndexNotBuilt is returned by Search when an index has vectors but no
// searchable graph metadata yet.
var ErrIndexNotBuilt = errors.New("fasthnsw: index is not built")
