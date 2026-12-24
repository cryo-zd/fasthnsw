package core

import (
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
