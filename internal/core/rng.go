package core

// mixSeed derives deterministic independent random streams from one user seed.
func mixSeed(seed int64, values ...int64) int64 {
	x := uint64(seed) + 0x9e3779b97f4a7c15
	for _, value := range values {
		x ^= uint64(value) + 0x9e3779b97f4a7c15 + (x << 6) + (x >> 2)
	}
	x ^= x >> 30
	x *= 0xbf58476d1ce4e5b9
	x ^= x >> 27
	x *= 0x94d049bb133111eb
	x ^= x >> 31
	return int64(x)
}

// splitmix64 derives pseudo-random ids without allocating a per-node
// math/rand source during KNNG initialization.
func splitmix64(x uint64) uint64 {
	x += 0x9e3779b97f4a7c15
	x ^= x >> 30
	x *= 0xbf58476d1ce4e5b9
	x ^= x >> 27
	x *= 0x94d049bb133111eb
	return x ^ (x >> 31)
}
