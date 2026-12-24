package core

import "slices"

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
