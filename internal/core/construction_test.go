package core

import (
	"reflect"
	"testing"

	"github.com/cryo-zd/fasthnsw/internal/synth"
)

func TestBuildSearchBasics(t *testing.T) {
	tests := []struct {
		name    string
		cfg     Config
		vectors [][]float32
		query   []float32
		k       int
		ef      int
	}{
		{
			name:    "tiny complete layer",
			cfg:     Config{Dim: 2, M: 4, K0: 4, EfConstruction: 4, Seed: 11},
			vectors: [][]float32{{0, 0}, {1, 0}, {2, 0}, {3, 0}},
			query:   []float32{0.1, 0},
			k:       2,
			ef:      4,
		},
		{
			name:    "single vector",
			cfg:     Config{Dim: 2},
			vectors: [][]float32{{3, 4}},
			query:   []float32{3, 4},
			k:       1,
			ef:      1,
		},
		{
			name:    "cosine",
			cfg:     Config{Metric: MetricCosine, Dim: 2, M: 4, K0: 4, EfConstruction: 4},
			vectors: [][]float32{{1, 0}, {0, 1}, {1, 1}},
			query:   []float32{1, 0},
			k:       2,
			ef:      3,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			idx := mustBuildIndex(t, tt.cfg, tt.vectors)
			got, err := idx.Search(tt.query, tt.k, tt.ef)
			if err != nil {
				t.Fatalf("Search returned error: %v", err)
			}
			want, err := ExactTopK(idx.vectors, idx.dim, idx.cfg.Metric, tt.query, tt.k)
			if err != nil {
				t.Fatalf("ExactTopK returned error: %v", err)
			}
			assertResults(t, got, want)
		})
	}
}

func TestBuildIsDeterministicWithFixedSeed(t *testing.T) {
	vectors := synth.UniformVectors(48, 3)
	cfg := Config{Dim: 3, M: 4, K0: 8, EfConstruction: 8, Iterations: 1, Seed: 17}

	left := mustBuildIndex(t, cfg, vectors)
	right := mustBuildIndex(t, cfg, vectors)

	if !reflect.DeepEqual(left.levels, right.levels) {
		t.Fatalf("levels differ under fixed seed:\nleft=%v\nright=%v", left.levels, right.levels)
	}
	if left.entryPoint != right.entryPoint || left.maxLayer != right.maxLayer {
		t.Fatalf("graph metadata differs: entry %d/%d maxLayer %d/%d", left.entryPoint, right.entryPoint, left.maxLayer, right.maxLayer)
	}
	if !reflect.DeepEqual(left.layers, right.layers) {
		t.Fatal("layers differ under fixed seed")
	}
}

func TestBuildIsDeterministicAcrossWorkerCounts(t *testing.T) {
	vectors := synth.UniformVectors(96, 4)
	cfg := Config{
		Dim:               4,
		M:                 4,
		K0:                8,
		CandidateK:        8,
		ConstructionL:     12,
		Iterations:        1,
		Seed:              29,
		CandidateRecall:   0.90,
		CandidateControls: 32,
	}

	sequential := mustBuildIndex(t, withWorkers(cfg, 1), vectors)
	parallel := mustBuildIndex(t, withWorkers(cfg, 4), vectors)
	if !reflect.DeepEqual(sequential.levels, parallel.levels) ||
		!reflect.DeepEqual(sequential.layers, parallel.layers) ||
		sequential.entryPoint != parallel.entryPoint ||
		sequential.maxLayer != parallel.maxLayer {
		t.Fatal("build differs across worker counts")
	}

	query := []float32{0.2, 0.4, 0.6, 0.8}
	left, err := sequential.Search(query, 5, 16)
	if err != nil {
		t.Fatalf("sequential Search returned error: %v", err)
	}
	right, err := parallel.Search(query, 5, 16)
	if err != nil {
		t.Fatalf("parallel Search returned error: %v", err)
	}
	assertResults(t, right, left)
}

func TestBuildSatisfiesGraphInvariants(t *testing.T) {
	idx := mustBuildIndex(t, Config{Dim: 2, M: 4, K0: 8, EfConstruction: 8, Iterations: 1, Seed: 23}, synth.UniformVectors(40, 2))
	if err := validateLayerAdjacency(idx.cfg, idx.levels, idx.layers, idx.count, idx.entryPoint, idx.maxLayer); err != nil {
		t.Fatalf("built graph is invalid: %v", err)
	}
	if idx.levels[idx.entryPoint] != idx.maxLayer {
		t.Fatalf("entry point level = %d, want max layer %d", idx.levels[idx.entryPoint], idx.maxLayer)
	}
}

func TestBuildConstructionLayoutOrdersLabelsByDescendingLayer(t *testing.T) {
	levels := []int{0, 2, 1, 2, 0, 3}
	layout := buildConstructionLayout(levels, maxAssignedLayer(levels))
	assertIntSlice(t, layout.labels, []int{5, 1, 3, 2, 0, 4})
	assertIntSlice(t, layout.layerCounts, []int{6, 4, 3, 1})
}

func TestAssignLevelsUsesSeed(t *testing.T) {
	left := assignLevels(512, 8, 1)
	right := assignLevels(512, 8, 2)
	if reflect.DeepEqual(left, right) {
		t.Fatal("assignLevels produced identical levels for different seeds")
	}
}

func TestBuildHNSWLayerCompletesWhenDegreeEqualsBound(t *testing.T) {
	flat, dim, err := FlattenVectors(lineVectors(3), 0, MetricL2)
	if err != nil {
		t.Fatalf("FlattenVectors returned error: %v", err)
	}
	got, err := buildHNSWLayer(1, []int{0, 1, 2}, flat, dim, Config{Metric: MetricL2}, 2)
	if err != nil {
		t.Fatalf("buildHNSWLayer returned error: %v", err)
	}
	for sourceID, neighbors := range got {
		if len(neighbors) != 2 {
			t.Fatalf("len(adjacency[%d]) = %d, want complete degree 2: %v", sourceID, len(neighbors), neighbors)
		}
	}
}

func TestBuildHNSWLayerUsesConstructionLocalVectorOrder(t *testing.T) {
	flat, dim, err := FlattenVectors([][]float32{
		{100},
		{0},
		{2},
	}, 0, MetricL2)
	if err != nil {
		t.Fatalf("FlattenVectors returned error: %v", err)
	}
	labels := []int{1, 2, 0}
	constructionVectors := copyLayoutVectors(labels, flat, dim)

	got, err := buildHNSWLayer(0, labels, constructionVectors, dim, Config{Metric: MetricL2}, 2)
	if err != nil {
		t.Fatalf("buildHNSWLayer returned error: %v", err)
	}
	assertAdjacency(t, got, [][]int{
		{1, 2},
		{0, 2},
		{1, 0},
	})
}

func TestFinalHNSWLayerUsesRNGPruning(t *testing.T) {
	flat, dim, err := FlattenVectors([][]float32{
		{0, 0},
		{1, 0},
		{1, 1},
	}, 0, MetricL2)
	if err != nil {
		t.Fatalf("FlattenVectors returned error: %v", err)
	}
	candidates := [][]candidate{
		{{id: 1}, {id: 2}},
		nil,
		nil,
	}

	finalLayer, err := buildFinalHNSWLayer(candidates, 4, flat, dim, MetricL2, 1)
	if err != nil {
		t.Fatalf("buildFinalHNSWLayer returned error: %v", err)
	}
	alphaLayer, err := buildPrunedLayer(candidates, 4, alphaPruneMode(120), flat, dim, MetricL2, 1)
	if err != nil {
		t.Fatalf("buildPrunedLayer alpha returned error: %v", err)
	}
	assertAdjacency(t, [][]int{finalLayer[0]}, [][]int{{1}})
	assertAdjacency(t, [][]int{alphaLayer[0]}, [][]int{{1, 2}})
}

func TestFinalHNSWLayerDoesNotRepairWeakComponents(t *testing.T) {
	flat, dim, err := FlattenVectors([][]float32{
		{0},
		{1},
		{10},
		{11},
	}, 0, MetricL2)
	if err != nil {
		t.Fatalf("FlattenVectors returned error: %v", err)
	}
	candidates := [][]candidate{
		{{id: 1}},
		{{id: 0}},
		{{id: 3}},
		{{id: 2}},
	}

	got, err := buildFinalHNSWLayer(candidates, 2, flat, dim, MetricL2, 1)
	if err != nil {
		t.Fatalf("buildFinalHNSWLayer returned error: %v", err)
	}
	assertAdjacency(t, got, [][]int{
		{1},
		{0},
		{3},
		{2},
	})
}

func withWorkers(cfg Config, workers int) Config {
	cfg.Workers = workers
	return cfg
}

func assertIntSlice(t *testing.T, got []int, want []int) {
	t.Helper()
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("slice = %v, want %v", got, want)
	}
}
