package baseline

import (
	"testing"
	"time"

	"github.com/cryo-zd/fasthnsw"
	"github.com/cryo-zd/fasthnsw/internal/core"
	"github.com/cryo-zd/fasthnsw/internal/eval"
	"github.com/cryo-zd/fasthnsw/internal/synth"
)

var benchmarkIndexSink *fasthnsw.Index

func BenchmarkBuildAlgorithms(b *testing.B) {
	vectors := synth.ClusteredVectors(1024, 16, 32)
	queries := synth.ClusteredQueries(16, 16, 32)
	cfg := fasthnsw.Config{
		Dim:               16,
		M:                 12,
		K0:                48,
		CandidateK:        48,
		ConstructionL:     48,
		Iterations:        1,
		Seed:              101,
		CandidateRecall:   0.90,
		CandidateControls: 128,
		Workers:           1,
	}

	b.Run("fasthnsw", func(b *testing.B) {
		benchmarkBuildFactory(b, vectors, queries, cfg.Metric, func() (*fasthnsw.Index, error) {
			idx, err := fasthnsw.New(cfg)
			if err != nil {
				return nil, err
			}
			if err := idx.Build(vectors); err != nil {
				return nil, err
			}
			return idx, nil
		})
	})
	b.Run("hnsw", func(b *testing.B) {
		benchmarkBuildFactory(b, vectors, queries, cfg.Metric, func() (*fasthnsw.Index, error) {
			return Build(cfg, vectors)
		})
	})
}

func benchmarkBuildFactory(b *testing.B, base, queries [][]float32, metric fasthnsw.Metric, build func() (*fasthnsw.Index, error)) {
	b.Helper()
	recall, qps := measureConstructionQuality(b, base, queries, metric, build, 10, 64)

	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		idx, err := build()
		if err != nil {
			b.Fatalf("build returned error: %v", err)
		}
		benchmarkIndexSink = idx
	}
	b.StopTimer()
	b.ReportMetric(recall, "recall@10")
	b.ReportMetric(qps, "qps")
}

func measureConstructionQuality(b *testing.B, base, queries [][]float32, metric fasthnsw.Metric, build func() (*fasthnsw.Index, error), k int, efSearch int) (float64, float64) {
	b.Helper()
	idx, err := build()
	if err != nil {
		b.Fatalf("quality build returned error: %v", err)
	}
	flat, dim, err := core.FlattenVectors(base, 0, metric)
	if err != nil {
		b.Fatalf("FlattenVectors returned error: %v", err)
	}

	var hits int
	var total int
	for _, query := range queries {
		exact, err := core.ExactTopK(flat, dim, metric, query, k)
		if err != nil {
			b.Fatalf("ExactTopK returned error: %v", err)
		}
		got, err := idx.Search(query, k, efSearch)
		if err != nil {
			b.Fatalf("Search returned error: %v", err)
		}
		queryHits, queryTotal := eval.CountHitsAtK(core.ResultIDs(got, k), core.ResultIDs(exact, k), k)
		hits += queryHits
		total += queryTotal
	}
	recall := 0.0
	if total > 0 {
		recall = float64(hits) / float64(total)
	}

	const searchRepeats = 4
	start := time.Now()
	var searches int
	for range searchRepeats {
		for _, query := range queries {
			if _, err := idx.Search(query, k, efSearch); err != nil {
				b.Fatalf("Search returned error during QPS report: %v", err)
			}
			searches++
		}
	}
	elapsed := time.Since(start)
	qps := 0.0
	if elapsed > 0 {
		qps = float64(searches) / elapsed.Seconds()
	}
	return recall, qps
}
