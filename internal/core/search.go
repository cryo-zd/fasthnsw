package core

import (
	"fmt"
	"slices"
)

// Result is one nearest-neighbor result returned by Search.
type Result struct {
	ID       int
	Distance float32
}

// ResultIDs returns up to limit ids from already ordered results.
// It is used by validation and tests that compare result sets without
// duplicating result-to-id adapter loops.
func ResultIDs(results []Result, limit int) []int {
	if limit < 0 || limit > len(results) {
		limit = len(results)
	}
	ids := make([]int, limit)
	for i := 0; i < limit; i++ {
		ids[i] = results[i].ID
	}
	return ids
}

// betterResult reports whether a should sort before b in public result order.
// Distances sort ascending, and equal distances break ties by smaller id.
func betterResult(a, b Result) bool {
	return compareDistanceID(a.Distance, a.ID, b.Distance, b.ID) < 0
}

// worseResult reports whether a should sort after b in public result order.
// It is used by max-heaps that keep the farthest retained result at the root.
func worseResult(a, b Result) bool {
	return compareDistanceID(a.Distance, a.ID, b.Distance, b.ID) > 0
}

// compareDistanceID returns the deterministic nearest-neighbor ordering for
// two (distance, id) pairs: distance ascending, then id ascending.
func compareDistanceID(aDistance float32, aID int, bDistance float32, bID int) int {
	if aDistance < bDistance {
		return -1
	}
	if aDistance > bDistance {
		return 1
	}
	if aID < bID {
		return -1
	}
	if aID > bID {
		return 1
	}
	return 0
}

// heapSlice is implemented by every concrete heap type below. Methods are on
// concrete named slice types so generic heap operations stay statically
// dispatched while the sift logic lives in one place.
type heapSlice[T any] interface {
	~[]T
	Len() int
	less(i, j int) bool
	swap(i, j int)
}

func heapUp[T any, H heapSlice[T]](h H, child int) {
	for child > 0 {
		parent := (child - 1) / 2
		if !h.less(child, parent) {
			return
		}
		h.swap(parent, child)
		child = parent
	}
}

func heapDown[T any, H heapSlice[T]](h H, parent int) {
	n := h.Len()
	for {
		left := 2*parent + 1
		if left >= n {
			return
		}
		best := left
		right := left + 1
		if right < n && h.less(right, left) {
			best = right
		}
		if !h.less(best, parent) {
			return
		}
		h.swap(parent, best)
		parent = best
	}
}

func heapInit[T any, H heapSlice[T]](h H) {
	for i := h.Len()/2 - 1; i >= 0; i-- {
		heapDown[T, H](h, i)
	}
}

func heapPush[T any, H heapSlice[T]](h *H, value T) {
	*h = append(*h, value)
	heapUp[T, H](*h, (*h).Len()-1)
}

func heapPop[T any, H heapSlice[T]](h *H) T {
	old := *h
	root := old[0]
	last := len(old) - 1
	if last > 0 {
		old[0] = old[last]
		*h = old[:last]
		heapDown[T, H](*h, 0)
	} else {
		*h = old[:0]
	}
	return root
}

func heapReplaceRoot[T any, H heapSlice[T]](h H, value T) {
	h[0] = value
	heapDown[T, H](h, 0)
}

// resultMinHeap orders Result values nearest-first. HNSW uses it for the
// candidate set C so SEARCH-LAYER expands the closest unexpanded candidate.
type resultMinHeap []Result

func (h resultMinHeap) Len() int            { return len(h) }
func (h resultMinHeap) less(i, j int) bool  { return betterResult(h[i], h[j]) }
func (h resultMinHeap) swap(i, j int)       { h[i], h[j] = h[j], h[i] }
func (h *resultMinHeap) init()              { heapInit[Result, resultMinHeap](*h) }
func (h *resultMinHeap) push(result Result) { heapPush[Result, resultMinHeap](h, result) }
func (h *resultMinHeap) pop() Result        { return heapPop[Result, resultMinHeap](h) }

// resultMaxHeap orders Result values farthest-first. HNSW uses it for the
// result set W so the farthest retained result stays at the root.
type resultMaxHeap []Result

func (h resultMaxHeap) Len() int            { return len(h) }
func (h resultMaxHeap) less(i, j int) bool  { return worseResult(h[i], h[j]) }
func (h resultMaxHeap) swap(i, j int)       { h[i], h[j] = h[j], h[i] }
func (h *resultMaxHeap) init()              { heapInit[Result, resultMaxHeap](*h) }
func (h *resultMaxHeap) push(result Result) { heapPush[Result, resultMaxHeap](h, result) }

func (h resultMaxHeap) replaceWorst(result Result) {
	heapReplaceRoot[Result, resultMaxHeap](h, result)
}

func (h *resultMaxHeap) pop() Result  { return heapPop[Result, resultMaxHeap](h) }
func (h resultMaxHeap) worst() Result { return h[0] }

// sorted returns results in public order (nearest first, then id). It sorts
// the heap storage in place; callers must not use the heap afterwards.
func (h resultMaxHeap) sorted() []Result {
	slices.SortFunc(h, func(a, b Result) int {
		return compareDistanceID(a.Distance, a.ID, b.Distance, b.ID)
	})
	return h
}

// candidateMaxHeap keeps the farthest retained candidate at the root so
// candidate generation can maintain a bounded top-k set in O(log k).
type candidateMaxHeap []candidate

func (h candidateMaxHeap) Len() int           { return len(h) }
func (h candidateMaxHeap) less(i, j int) bool { return worseCandidate(h[i], h[j]) }
func (h candidateMaxHeap) swap(i, j int)      { h[i], h[j] = h[j], h[i] }
func (h *candidateMaxHeap) init()             { heapInit[candidate, candidateMaxHeap](*h) }
func (h *candidateMaxHeap) push(next candidate) {
	heapPush[candidate, candidateMaxHeap](h, next)
}

func (h candidateMaxHeap) replaceWorst(next candidate) {
	heapReplaceRoot[candidate, candidateMaxHeap](h, next)
}

func (h *candidateMaxHeap) pop() candidate  { return heapPop[candidate, candidateMaxHeap](h) }
func (h candidateMaxHeap) worst() candidate { return h[0] }

// sorted returns candidates in construction order (nearest first, then id).
// It sorts the heap storage in place; callers must not use the heap afterwards.
func (h candidateMaxHeap) sorted() []candidate {
	slices.SortFunc(h, func(a, b candidate) int {
		return compareDistanceID(a.distance, a.id, b.distance, b.id)
	})
	return h
}

// graphSearchScratch owns temporary state for one or more SEARCH-LAYER calls.
// It is query-local or construction-loop-local scratch, not shared index state,
// so callers can reduce allocations without introducing synchronization or
// cross-query reuse.
type graphSearchScratch struct {
	visited    []uint32
	visitMark  uint32
	candidates resultMinHeap
	results    resultMaxHeap
}

// makeGraphSearchScratches creates one SEARCH-LAYER scratch object per worker.
// The visited mark table and heaps are mutable, so construction parallelism
// must never share a scratch object between goroutines.
func makeGraphSearchScratches(workers int, count int, ef int) []graphSearchScratch {
	scratches := make([]graphSearchScratch, workers)
	for i := range scratches {
		scratches[i].reserve(count, ef)
	}
	return scratches
}

func (scratch *graphSearchScratch) reset(count int, ef int) {
	scratch.reserve(count, ef)
	scratch.visitMark++
	if scratch.visitMark == 0 {
		allVisited := scratch.visited[:cap(scratch.visited)]
		clear(allVisited)
		scratch.visitMark = 1
	}
}

func (scratch *graphSearchScratch) reserve(count int, ef int) {
	if cap(scratch.visited) < count {
		scratch.visited = make([]uint32, count)
		scratch.visitMark = 0
	} else {
		scratch.visited = scratch.visited[:count]
	}

	if cap(scratch.candidates) < ef {
		scratch.candidates = make(resultMinHeap, 0, ef)
	} else {
		scratch.candidates = scratch.candidates[:0]
	}
	if cap(scratch.results) < ef {
		scratch.results = make(resultMaxHeap, 0, ef)
	} else {
		scratch.results = scratch.results[:0]
	}
}

func (scratch *graphSearchScratch) isVisited(id int) bool {
	return scratch.visited[id] == scratch.visitMark
}

func (scratch *graphSearchScratch) markVisited(id int) {
	scratch.visited[id] = scratch.visitMark
}

func (scratch *graphSearchScratch) sortedResults(limit int) []Result {
	if limit < 0 || limit > scratch.results.Len() {
		limit = scratch.results.Len()
	}
	results := scratch.results.sorted()
	return results[:limit]
}

// graphSearchLayer implements the HNSW SEARCH-LAYER routine over one adjacency
// table. The query must already be in the representation expected by the
// metric; public Search normalizes cosine queries before calling this helper,
// while construction code searches with stored vectors that are already
// normalized when the metric is cosine.
func graphSearchLayer(adjacency [][]int, vectors []float32, dim int, metric Metric, entry int, query []float32, ef int, scratch *graphSearchScratch) []Result {
	if scratch == nil {
		scratch = &graphSearchScratch{}
	}
	if !graphSearchLayerInto(adjacency, vectors, dim, metric, entry, query, ef, scratch) {
		return nil
	}
	return scratch.sortedResults(scratch.results.Len())
}

func graphSearchLayerTopK(adjacency [][]int, vectors []float32, dim int, metric Metric, entry int, query []float32, ef int, k int, scratch *graphSearchScratch) []Result {
	if scratch == nil {
		scratch = &graphSearchScratch{}
	}
	if !graphSearchLayerInto(adjacency, vectors, dim, metric, entry, query, ef, scratch) {
		return nil
	}
	return scratch.sortedResults(k)
}

func graphSearchLayerInto(adjacency [][]int, vectors []float32, dim int, metric Metric, entry int, query []float32, ef int, scratch *graphSearchScratch) bool {
	return graphSearchLayerFromEntriesInto(adjacency, vectors, dim, metric, []int{entry}, query, ef, scratch)
}

// graphSearchLayerFromEntries runs HNSW SEARCH-LAYER with one or more entry
// points. Standard incremental HNSW construction carries the result set from
// one layer into the next as multiple entry points; public queries still use
// the singleton wrapper above.
func graphSearchLayerFromEntries(adjacency [][]int, vectors []float32, dim int, metric Metric, entries []int, query []float32, ef int, scratch *graphSearchScratch) []Result {
	if scratch == nil {
		scratch = &graphSearchScratch{}
	}
	if !graphSearchLayerFromEntriesInto(adjacency, vectors, dim, metric, entries, query, ef, scratch) {
		return nil
	}
	return scratch.sortedResults(scratch.results.Len())
}

func graphSearchLayerFromEntriesInto(adjacency [][]int, vectors []float32, dim int, metric Metric, entries []int, query []float32, ef int, scratch *graphSearchScratch) bool {
	count := len(adjacency)
	if ef <= 0 || len(entries) == 0 {
		return false
	}
	if scratch == nil {
		scratch = &graphSearchScratch{}
	}
	scratch.reset(count, ef)

	for _, entry := range entries {
		if entry < 0 || entry >= count || scratch.isVisited(entry) {
			continue
		}
		scratch.markVisited(entry)
		result := resultForNode(vectors, dim, metric, entry, query)
		if scratch.results.Len() < ef {
			scratch.candidates.push(result)
			scratch.results.push(result)
			continue
		}
		if betterResult(result, scratch.results.worst()) {
			scratch.candidates.push(result)
			scratch.results.replaceWorst(result)
		}
	}
	if scratch.results.Len() == 0 {
		return false
	}

	for scratch.candidates.Len() > 0 {
		current := scratch.candidates.pop()
		if scratch.results.Len() > 0 && current.Distance > scratch.results.worst().Distance {
			break
		}

		for _, neighborID := range adjacency[current.ID] {
			if neighborID < 0 || neighborID >= count || scratch.isVisited(neighborID) {
				continue
			}
			scratch.markVisited(neighborID)

			candidate := resultForNode(vectors, dim, metric, neighborID, query)
			if scratch.results.Len() < ef {
				scratch.candidates.push(candidate)
				scratch.results.push(candidate)
				continue
			}
			if betterResult(candidate, scratch.results.worst()) {
				scratch.candidates.push(candidate)
				scratch.results.replaceWorst(candidate)
			}
		}
	}

	return scratch.results.Len() > 0
}

// resultForNode computes a query result for one stored vector id.
func resultForNode(vectors []float32, dim int, metric Metric, id int, query []float32) Result {
	return Result{
		ID:       id,
		Distance: distance(metric, vectorAt(vectors, dim, id), query),
	}
}

// search runs the standard HNSW query procedure with a query already prepared
// for the index metric. Each upper layer calls SEARCH-LAYER with ef=1, then
// layer 0 calls SEARCH-LAYER with the caller-provided efSearch and returns the
// best k results.
func (idx *Index) search(query []float32, k int, efSearch int) ([]Result, error) {
	entry := idx.entryPoint
	var scratch graphSearchScratch
	scratch.reserve(idx.count, efSearch)
	for layer := idx.maxLayer; layer > 0; layer-- {
		if !idx.searchLayerInto(layer, entry, query, 1, &scratch) {
			return nil, ErrIndexNotBuilt
		}
		entry = scratch.results[0].ID
	}

	results := idx.searchLayerTopK(0, entry, query, efSearch, k, &scratch)
	if len(results) == 0 {
		return nil, ErrIndexNotBuilt
	}
	return results, nil
}

// searchLayer implements the HNSW SEARCH-LAYER routine.
//
// The candidate set C is a nearest-first min-heap because the algorithm must
// expand the closest unexpanded candidate next. The result set W is a
// farthest-first max-heap because the algorithm repeatedly compares against,
// and evicts, the current worst retained result. Using a max-heap for C would
// expand the farthest candidate first and would not match HNSW search.
func (idx *Index) searchLayerInto(layer int, entry int, query []float32, ef int, scratch *graphSearchScratch) bool {
	return graphSearchLayerInto(idx.layers[layer], idx.vectors, idx.dim, idx.cfg.Metric, entry, query, ef, scratch)
}

func (idx *Index) searchLayerTopK(layer int, entry int, query []float32, ef int, k int, scratch *graphSearchScratch) []Result {
	return graphSearchLayerTopK(idx.layers[layer], idx.vectors, idx.dim, idx.cfg.Metric, entry, query, ef, k, scratch)
}

// ExactTopK scans every stored vector and returns the exact nearest neighbors.
// It is an internal correctness oracle for tests, recall checks, and future
// benchmarks; the public Search API should use graph search once implemented.
func ExactTopK(vectors []float32, dim int, metric Metric, query []float32, k int) ([]Result, error) {
	if dim <= 0 {
		return nil, fmt.Errorf("fasthnsw: vector dimension must be positive")
	}
	if len(vectors)%dim != 0 {
		return nil, fmt.Errorf("fasthnsw: flat vector storage is not aligned to dimension")
	}
	if len(query) != dim {
		return nil, fmt.Errorf("fasthnsw: query vector has dimension %d, want %d", len(query), dim)
	}
	if k <= 0 {
		return nil, fmt.Errorf("fasthnsw: k must be positive")
	}

	query, err := prepareQuery(metric, query)
	if err != nil {
		return nil, err
	}

	count := len(vectors) / dim
	if k > count {
		k = count
	}

	results := make(resultMaxHeap, 0, k)
	for id := range count {
		result := Result{
			ID:       id,
			Distance: distance(metric, vectorAt(vectors, dim, id), query),
		}
		if results.Len() < k {
			results.push(result)
			continue
		}
		if betterResult(result, results.worst()) {
			results.replaceWorst(result)
		}
	}
	return results.sorted(), nil
}
