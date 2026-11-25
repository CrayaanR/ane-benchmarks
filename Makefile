CC := xcrun clang
CFLAGS := -O2 -fobjc-arc
FRAMEWORKS := -framework Foundation -framework IOSurface

.PHONY: all
all: build/upstream-smoke build/square

build/%: benchmarks/%.m
	mkdir -p build
	$(CC) $(CFLAGS) $< $(FRAMEWORKS) -o $@
