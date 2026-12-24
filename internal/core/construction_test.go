package core

import (
	"reflect"
	"testing"

	"github.com/cryo-zd/fasthnsw/internal/synth"
)

func TestBuildSearchesTinyCompleteLayer(t *testing.T) {
	vectors := [][]float32{
		{0, 0},
		{1, 0},
		{2, 0},
		{3, 0},
	}
	idx, err := New(Config{Dim: 2, M: 4, K0: 4, EfConstruction: 4, Seed: 11})
	if err != nil {
		t.Fatalf("New returned error: %v", err)
	}
	if err := idx.Build(vectors); err != nil {
		t.Fatalf("Build returned error: %v", err)
	}

	got, err := idx.Search([]float32{0.1, 0}, 2, 4)
	if err != nil {
		t.Fatalf("Search returned error: %v", err)
	}
	want, err := ExactTopK(idx.vectors, idx.dim, idx.cfg.Metric, []float32{0.1, 0}, 2)
	if err != nil {
		t.Fatalf("ExactTopK returned error: %v", err)
	}
	assertResults(t, got, want)
}

func TestBuildSearchesSingleVector(t *testing.T) {
	idx := mustBuildIndex(t, Config{Dim: 2}, [][]float32{{3, 4}})

	got, err := idx.Search([]float32{3, 4}, 1, 1)
	if err != nil {
		t.Fatalf("Search returned error: %v", err)
	}
	assertResults(t, got, []Result{{ID: 0, Distance: 0}})
}

func TestBuildSearchesCosineIndex(t *testing.T) {
	vectors := [][]float32{
		{1, 0},
		{0, 1},
		{1, 1},
	}
	idx, err := New(Config{Metric: MetricCosine, Dim: 2, M: 4, K0: 4, EfConstruction: 4})
	if err != nil {
		t.Fatalf("New returned error: %v", err)
	}
	if err := idx.Build(vectors); err != nil {
		t.Fatalf("Build returned error: %v", err)
	}

	got, err := idx.Search([]float32{1, 0}, 2, 3)
	if err != nil {
		t.Fatalf("Search returned error: %v", err)
	}
	want, err := ExactTopK(idx.vectors, idx.dim, idx.cfg.Metric, []float32{1, 0}, 2)
	if err != nil {
		t.Fatalf("ExactTopK returned error: %v", err)
	}
	assertResults(t, got, want)
}

func TestBuildUsesDoubleDegreeOnBaseLayer(t *testing.T) {
	idx := mustBuildIndex(t, Config{Dim: 1, M: 2, K0: 4, EfConstruction: 4, Seed: 3}, lineVectors(4))

	if len(idx.layers) == 0 {
		t.Fatal("idx.layers is empty")
	}
	for sourceID, neighbors := range idx.layers[0] {
		if len(neighbors) <= idx.cfg.M {
			t.Fatalf("base layer node %d degree = %d, want greater than M=%d in complete tiny layer", sourceID, len(neighbors), idx.cfg.M)
		}
		if len(neighbors) > layerMaxDegree(idx.cfg, 0) {
			t.Fatalf("base layer node %d degree = %d, want <= %d", sourceID, len(neighbors), layerMaxDegree(idx.cfg, 0))
		}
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
	if left.entryPoint != right.entryPoint {
		t.Fatalf("entryPoint = %d and %d, want equal", left.entryPoint, right.entryPoint)
	}
	if left.maxLayer != right.maxLayer {
		t.Fatalf("maxLayer = %d and %d, want equal", left.maxLayer, right.maxLayer)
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

	if !reflect.DeepEqual(sequential.levels, parallel.levels) {
		t.Fatalf("levels differ across worker counts:\nworkers=1 %v\nworkers=4 %v", sequential.levels, parallel.levels)
	}
	if sequential.entryPoint != parallel.entryPoint {
		t.Fatalf("entryPoint = %d and %d, want equal", sequential.entryPoint, parallel.entryPoint)
	}
	if sequential.maxLayer != parallel.maxLayer {
		t.Fatalf("maxLayer = %d and %d, want equal", sequential.maxLayer, parallel.maxLayer)
	}
	if !reflect.DeepEqual(sequential.layers, parallel.layers) {
		t.Fatal("layers differ across worker counts")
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
func withWorkers(cfg Config, workers int) Config {
	cfg.Workers = workers
	return cfg
}
func TestBuildLayerInvariants(t *testing.T) {
	vectors := synth.UniformVectors(40, 2)
	cfg := Config{Dim: 2, M: 4, K0: 8, EfConstruction: 8, Iterations: 1, Seed: 23}
	idx := mustBuildIndex(t, cfg, vectors)

	if !idx.graphReady {
		t.Fatal("idx.graphReady = false, want true")
	}
	if len(idx.layers) != idx.maxLayer+1 {
		t.Fatalf("len(layers) = %d, want %d", len(idx.layers), idx.maxLayer+1)
	}
	if idx.entryPoint < 0 || idx.entryPoint >= idx.count {
		t.Fatalf("entryPoint = %d out of range", idx.entryPoint)
	}
	if idx.levels[idx.entryPoint] != idx.maxLayer {
		t.Fatalf("entryPoint level = %d, want maxLayer %d", idx.levels[idx.entryPoint], idx.maxLayer)
	}

	for layerID, layer := range idx.layers {
		if len(layer) != idx.count {
			t.Fatalf("len(layers[%d]) = %d, want %d", layerID, len(layer), idx.count)
		}
		maxDegree := layerMaxDegree(idx.cfg, layerID)
		for sourceID, neighbors := range layer {
			if idx.levels[sourceID] < layerID && len(neighbors) != 0 {
				t.Fatalf("layer %d node %d has neighbors below assigned level: %v", layerID, sourceID, neighbors)
			}
			if len(neighbors) > maxDegree {
				t.Fatalf("layer %d node %d degree = %d, want <= %d: %v", layerID, sourceID, len(neighbors), maxDegree, neighbors)
			}
			seen := make(map[int]bool, len(neighbors))
			for _, neighborID := range neighbors {
				if neighborID == sourceID {
					t.Fatalf("layer %d node %d contains self edge: %v", layerID, sourceID, neighbors)
				}
				if neighborID < 0 || neighborID >= idx.count {
					t.Fatalf("layer %d node %d neighbor %d out of range", layerID, sourceID, neighborID)
				}
				if idx.levels[neighborID] < layerID {
					t.Fatalf("layer %d node %d links to node %d below layer", layerID, sourceID, neighborID)
				}
				if seen[neighborID] {
					t.Fatalf("layer %d node %d has duplicate neighbor %d: %v", layerID, sourceID, neighborID, neighbors)
				}
				seen[neighborID] = true
			}
		}
	}
}
